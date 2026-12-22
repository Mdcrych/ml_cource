import { useEffect, useRef, useState } from 'react'
import { App, Button, Collapse, Input, Select, Tabs, Upload } from 'antd'
import Shell from '../../Shell.jsx'
import AnnotateTab from './AnnotateTab.jsx'
import { api, errorText, saveBlob } from '../../api.js'

const MODES = [
  { value: '', label: 'Автоматически' },
  { value: 'pipeline', label: 'Детекторы и чтение TrOCR' },
  { value: 'lines', label: 'Чтение строк TrOCR' },
  { value: 'prepared', label: 'EasyOCR с подготовкой фото' },
  { value: 'baseline', label: 'EasyOCR без подготовки' },
]
const ANGLES = [
  { value: '', label: 'авто' },
  ...[0, 90, 180, 270].map((a) => ({ value: String(a), label: `${a}°` })),
]

/** Reference from the file name («… Плавка №2023-В203518 Лист №190302000.jpg»); used only to show it next to the answer. */
function expected(name) {
  const heat = /Плавка\s*№?\s*([^\s]+)/i.exec(name || '')
  const sheet = /Лист\s*№?\s*(\d+)/i.exec(name || '')
  return heat || sheet ? { heat: heat ? heat[1] : '', sheet: sheet ? sheet[1] : '' } : null
}
/** The year is not compared (on the plate it can differ from the file name): «2023-Z32223» -> «Z32223». */
const withoutYear = (v) => (v || '').replace(/^\s*20\d\d[\s\-–—]*/, '')
const same = (a, b) => {
  const norm = (v) => withoutYear(v).toUpperCase().replace(/[\s\-–—]/g, '').replace(/B/g, 'В')
  return norm(a) !== '' && norm(a) === norm(b)
}

/** Photo with a draggable selection rectangle; reports it in relative coordinates. */
function CropImage({ src, crop, onCrop }) {
  const ref = useRef(null)
  const start = useRef(null)
  const point = (e) => {
    const r = ref.current.getBoundingClientRect()
    return [
      Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
      Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
    ]
  }
  const down = (e) => {
    start.current = point(e)
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  const move = (e) => {
    if (!start.current) return
    const [x, y] = point(e)
    const [sx, sy] = start.current
    onCrop([Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)])
  }
  const up = () => {
    start.current = null
    if (crop && (crop[2] - crop[0] < 0.02 || crop[3] - crop[1] < 0.02)) onCrop(null)
  }
  return (
    <div
      className="photo"
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
    >
      <img ref={ref} src={src} alt="Исходное фото" draggable={false} />
      {crop && (
        <div
          className="photo-crop"
          style={{
            left: `${crop[0] * 100}%`,
            top: `${crop[1] * 100}%`,
            width: `${(crop[2] - crop[0]) * 100}%`,
            height: `${(crop[3] - crop[1]) * 100}%`,
          }}
        />
      )}
    </div>
  )
}

function Operator() {
  const { message } = App.useApp()
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [crop, setCrop] = useState(null)
  const [mode, setMode] = useState('')
  const [angle, setAngle] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [rec, setRec] = useState(null)
  const [heat, setHeat] = useState('')
  const [sheet, setSheet] = useState('')
  const [confirmed, setConfirmed] = useState(false)

  const [testFiles, setTestFiles] = useState([])
  const [modes, setModes] = useState(null) // modes the running service can execute
  useEffect(() => {
    api.get('/health').then(({ data }) => setModes(data.modes)).catch(() => setModes(null))
    api.get('/v1/test-photos').then(({ data }) => setTestFiles(data)).catch(() => setTestFiles([]))
  }, [])

  const loadTest = async (name) => {
    try {
      const { data } = await api.get('/v1/test-photos/image', { params: { file: name }, responseType: 'blob' })
      choose(new File([data], name, { type: data.type || 'image/jpeg' }))
    } catch (e) {
      setError(await errorText(e))
    }
  }
  const randomTest = () => loadTest(testFiles[Math.floor(Math.random() * testFiles.length)])

  const choose = (f) => {
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setCrop(null)
    setRec(null)
    setError('')
    return false // keep the file local until "Распознать"
  }

  const recognize = async () => {
    setError('')
    setRec(null)
    setLoading(true)
    const form = new FormData()
    form.append('file', file)
    if (mode) form.append('mode', mode)
    if (angle !== '') form.append('angle', angle)
    if (crop) form.append('crop', crop.map((v) => v.toFixed(4)).join(','))
    try {
      const { data } = await api.post('/v1/recognize', form)
      setRec(data)
      setHeat(data.heat)
      setSheet(data.sheet)
      setConfirmed(false)
    } catch (e) {
      setError(await errorText(e))
    } finally {
      setLoading(false)
    }
  }

  const save = async (nextHeat, nextSheet, confirm) => {
    try {
      const { data } = await api.post('/v1/confirm', {
        record_id: rec.record_id,
        heat: nextHeat,
        sheet: nextSheet,
        confirmed: confirm,
      })
      setConfirmed(data.confirmed)
      return data.confirmed
    } catch (e) {
      setError(await errorText(e))
      return false
    }
  }

  const edit = (setter, which) => (e) => {
    const value = e.target.value
    setter(value)
    setConfirmed(false) // any edit resets the confirmation
    save(which === 'heat' ? value : heat, which === 'sheet' ? value : sheet, false)
  }

  const confirm = async () => {
    if (!heat.trim() || !sheet.trim()) {
      setError('Заполните оба поля перед подтверждением')
      return
    }
    setError('')
    await save(heat, sheet, false) // the service confirms only values it has already stored
    if (await save(heat, sheet, true)) message.success('Проверка подтверждена')
  }

  const csv = async () => {
    try {
      const { data } = await api.get('/v1/export.csv', { params: { record_id: rec.record_id }, responseType: 'blob' })
      saveBlob(data, `marking_${rec.record_id}.csv`)
    } catch (e) {
      setError(await errorText(e))
    }
  }

  const truth = expected(file?.name)
  const verdict = (label, got, want) => (
    <tr key={label}>
      <td>{label}</td>
      <td className="mono">{got || '—'}</td>
      <td className="mono">{withoutYear(want) || '—'}</td>
      <td className={same(got, want) ? 'verdict-ok' : 'verdict-bad'}>{same(got, want) ? 'совпало' : 'не совпало'}</td>
    </tr>
  )
  const picker = (
    <Upload accept="image/jpeg,image/png" maxCount={1} showUploadList={false} beforeUpload={choose}>
      <Button type={file ? 'default' : 'primary'} size={file ? 'middle' : 'large'}>{file ? 'Другое фото' : 'Выбрать фото'}</Button>
    </Upload>
  )
  const samples = testFiles.length > 0 && (
    <div className="field">
      <label htmlFor="sample">Фото из тестового набора ({testFiles.length})</label>
      <div style={{ display: 'flex', gap: 8 }}>
        <Select id="sample" showSearch style={{ flex: 1, minWidth: 0 }} placeholder="Найти по номеру плавки" value={null} onChange={loadTest}
          options={testFiles.map((f) => ({ value: f, label: f.replace(/\.[^.]+$/, '') }))} />
        <Button onClick={randomTest}>Случайное</Button>
      </div>
    </div>
  )

  return (
    <div className="stack">
      {error && <div className="notice error" role="alert">{error}</div>}
      <div className="ocr-grid">
        <div className="panel">
          {!preview ? (
            <div className="stack">
              <div>
                <h2>Загрузите фото маркировки</h2>
                <ol className="steps">
                  <li>Выберите снимок JPG или PNG размером до 20 МБ.</li>
                  <li>Нажмите «Распознать». Ответ обычно готов за несколько секунд.</li>
                  <li>Сверьте номера с фото, исправьте ошибки и подтвердите.</li>
                </ol>
              </div>
              {picker}
              {samples}
            </div>
          ) : (
            <>
              <div className="panel-head">
                <h2 style={{ overflowWrap: 'anywhere' }}>{file.name}</h2>
                {picker}
              </div>
              <CropImage src={preview} crop={crop} onCrop={setCrop} />
              <div className="panel-head" style={{ margin: '10px 0 0' }}>
                <p className="muted">Если номер не найден, обведите маркировку мышью и распознайте ещё раз.</p>
                {crop && <Button size="small" onClick={() => setCrop(null)}>Убрать область</Button>}
              </div>
            </>
          )}
        </div>

        <div className="stack">
          <div className="panel stack">
            <Button type="primary" size="large" block loading={loading} disabled={!file} onClick={recognize}>
              {loading ? 'Распознаю' : rec ? 'Распознать ещё раз' : 'Распознать'}
            </Button>
            <Collapse
              ghost
              size="small"
              items={[{
                key: 'more',
                label: 'Дополнительные настройки',
                children: (
                  <div className="answer">
                    <div className="field">
                      <label htmlFor="mode">Способ чтения</label>
                      <Select id="mode" value={mode} onChange={setMode} options={MODES.filter((m) => !m.value || !modes || modes.includes(m.value))} />
                    </div>
                    <div className="field">
                      <label htmlFor="angle">Угол поворота</label>
                      <Select id="angle" value={angle} onChange={setAngle} options={ANGLES} />
                    </div>
                  </div>
                ),
              }]}
            />
            {preview && samples}
          </div>

          {rec && (
            <div className="panel stack">
              {rec.message && <div className="notice warn">{rec.message}</div>}
              <div className="answer">
                <div className="field">
                  <label htmlFor="heat">Номер плавки</label>
                  <Input id="heat" value={heat} onChange={edit(setHeat, 'heat')} placeholder="не распознано" size="large" />
                </div>
                <div className="field">
                  <label htmlFor="sheet">Номер листа</label>
                  <Input id="sheet" value={sheet} onChange={edit(setSheet, 'sheet')} placeholder="не распознано" size="large" />
                </div>
              </div>
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                <Button type="primary" onClick={confirm} disabled={confirmed}>{confirmed ? 'Подтверждено' : 'Подтвердить номера'}</Button>
                <Button onClick={csv}>Скачать CSV</Button>
              </div>
              <div>
                <img className="prepared" src={rec.prepared_image} alt="Маркировка после поворота и обрезки" />
                <p className="muted" style={{ marginTop: 6 }}>Область, которую прочитала модель. Время обработки: {String(rec.seconds).replace('.', ',')} с.</p>
              </div>
              {truth && (
                <div>
                  <h2>Сверка с именем файла</h2>
                  <table className="data">
                    <thead><tr><th>Поле</th><th>Модель</th><th>Имя файла</th><th>Итог</th></tr></thead>
                    <tbody>
                      {verdict('Плавка', rec.auto_heat, truth.heat)}
                      {verdict('Лист', rec.auto_sheet, truth.sheet)}
                    </tbody>
                  </table>
                  <p className="muted" style={{ marginTop: 6 }}>Год плавки не сравнивается. Имя файла в распознавании не участвует.</p>
                </div>
              )}
              <Collapse
                ghost
                size="small"
                items={[{
                  key: 'raw',
                  label: 'Подробности распознавания',
                  children: (
                    <>
                      <pre className="lines">
                        {rec.lines.map((l) => `${l.text}   (${l.confidence})`).join('\n') || 'текст не найден'}
                      </pre>
                      <p className="muted" style={{ marginTop: 8 }}>
                        Режим {rec.params.mode}, ориентация {rec.orientation_used}, правило {rec.rule}
                        {rec.preparation_log.length > 0 && `. ${rec.preparation_log.join('; ')}`}
                      </p>
                    </>
                  ),
                }]}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default function OcrApp() {
  return (
    <Shell
      title="Считывание маркировки проката"
      subtitle="Сервис читает номер плавки и номер листа с фотографии. Оператор сверяет ответ с фото и подтверждает его."
    >
      <Tabs
        defaultActiveKey={window.location.hash.startsWith('#annotate') ? 'annotate' : 'operator'}
        items={[
          { key: 'operator', label: 'Распознавание', children: <Operator /> },
          { key: 'annotate', label: 'Разметка', children: <AnnotateTab /> },
        ]}
      />
    </Shell>
  )
}
