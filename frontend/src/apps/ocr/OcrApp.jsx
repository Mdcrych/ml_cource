import { useEffect, useRef, useState } from 'react'
import { Alert, App, Button, Card, Col, Flex, Input, Row, Select, Space, Tabs, Tag, Typography, Upload } from 'antd'
import Shell from '../../Shell.jsx'
import AnnotateTab from './AnnotateTab.jsx'
import { api, errorText, saveBlob } from '../../api.js'

const MODES = [
  { value: '', label: 'по умолчанию' },
  { value: 'pipeline', label: 'нейросеть (детекторы + чтение)' },
  { value: 'lines', label: 'нейросеть (чтение строк)' },
  { value: 'prepared', label: 'с подготовкой' },
  { value: 'baseline', label: 'без подготовки' },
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
      style={{ position: 'relative', display: 'inline-block', maxWidth: '100%', touchAction: 'none', userSelect: 'none' }}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
    >
      <img ref={ref} src={src} alt="Исходное фото" style={{ maxWidth: '100%', display: 'block', borderRadius: 6 }} />
      {crop && (
        <div
          style={{
            position: 'absolute',
            left: `${crop[0] * 100}%`,
            top: `${crop[1] * 100}%`,
            width: `${(crop[2] - crop[0]) * 100}%`,
            height: `${(crop[3] - crop[1]) * 100}%`,
            border: '2px solid #285f8f',
            background: 'rgba(40,95,143,.12)',
            pointerEvents: 'none',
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
  useEffect(() => {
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

  return (
    <Space direction="vertical" size="middle" style={{ width: '100%' }}>
      <Card variant="borderless">
        <Flex gap={12} wrap align="end">
          <Upload accept="image/jpeg,image/png" maxCount={1} showUploadList={false} beforeUpload={choose}>
            <Button>{file ? file.name : 'Выбрать фото (JPG/PNG, до 20 МБ)'}</Button>
          </Upload>
          {testFiles.length > 0 && (
            <Space direction="vertical" size={4}>
              <Typography.Text type="secondary">Фото из теста ({testFiles.length})</Typography.Text>
              <Space.Compact>
                <Select
                  showSearch
                  style={{ width: 260 }}
                  placeholder="выбрать из теста"
                  value={null}
                  onChange={loadTest}
                  options={testFiles.map((f) => ({ value: f, label: f.replace(/\.[^.]+$/, '') }))}
                />
                <Button onClick={randomTest}>Случайное</Button>
              </Space.Compact>
            </Space>
          )}
          <Space direction="vertical" size={4}>
            <Typography.Text type="secondary">Режим</Typography.Text>
            <Select style={{ width: 230 }} value={mode} onChange={setMode} options={MODES} />
          </Space>
          <Space direction="vertical" size={4}>
            <Typography.Text type="secondary">Угол поворота</Typography.Text>
            <Select style={{ width: 110 }} value={angle} onChange={setAngle} options={ANGLES} />
          </Space>
          <Button onClick={() => setCrop(null)} disabled={!crop}>
            Сбросить область
          </Button>
          <Button type="primary" loading={loading} disabled={!file} onClick={recognize}>
            Распознать
          </Button>
        </Flex>
        <Typography.Text type="secondary">Область маркировки можно выделить мышью на исходном фото (необязательно).</Typography.Text>
      </Card>
      {error && <Alert type="error" showIcon message={error} />}
      {rec?.message && <Alert type="warning" showIcon message={rec.message} />}
      {preview && (
        <Row gutter={[14, 14]}>
          <Col xs={24} md={12}>
            <Card size="small" title="Исходное фото">
              <CropImage src={preview} crop={crop} onCrop={setCrop} />
            </Card>
          </Col>
          <Col xs={24} md={12}>
            <Card size="small" title="Подготовленное изображение">
              {rec ? (
                <>
                  <img src={rec.prepared_image} alt="Подготовленное изображение" style={{ maxWidth: '100%', borderRadius: 6 }} />
                  <div>
                    <Typography.Text type="secondary">
                      режим: {rec.params.mode} · ориентация: {rec.orientation_used} · {rec.seconds} с
                      {rec.preparation_log.length > 0 && ` · ${rec.preparation_log.join('; ')}`}
                    </Typography.Text>
                  </div>
                </>
              ) : (
                <Typography.Text type="secondary">Появится после распознавания</Typography.Text>
              )}
            </Card>
          </Col>
        </Row>
      )}
      {rec && (
        <Card size="small" title="Результат">
          <Flex gap={12} wrap align="end">
            <Space direction="vertical" size={4}>
              <Typography.Text type="secondary">Номер плавки</Typography.Text>
              <Input value={heat} onChange={edit(setHeat, 'heat')} placeholder="не распознано" style={{ width: 240, fontFamily: 'monospace' }} size="large" />
            </Space>
            <Space direction="vertical" size={4}>
              <Typography.Text type="secondary">Номер листа</Typography.Text>
              <Input value={sheet} onChange={edit(setSheet, 'sheet')} placeholder="не распознано" style={{ width: 240, fontFamily: 'monospace' }} size="large" />
            </Space>
            <Button type="primary" size="large" onClick={confirm}>
              Подтвердить проверку
            </Button>
            <Button size="large" onClick={csv}>
              Скачать CSV
            </Button>
            {confirmed && <Tag color="success">Проверка подтверждена</Tag>}
          </Flex>
          <Typography.Paragraph type="secondary" style={{ marginTop: 12 }}>
            Автоматический ответ: плавка — {rec.heat_display}; лист — {rec.sheet_display} (правило: {rec.rule})
          </Typography.Paragraph>
          {(() => {
            const truth = expected(file?.name)
            if (!truth) return null
            const row = (label, got, want) => (
              <tr key={label}>
                <td>{label}</td>
                <td style={{ fontFamily: 'monospace' }}>{got || 'не распознано'}</td>
                <td style={{ fontFamily: 'monospace' }}>{withoutYear(want) || '—'}</td>
                <td>{same(got, want) ? <Tag color="success">совпало</Tag> : <Tag color="error">не совпало</Tag>}</td>
              </tr>
            )
            return (
              <div style={{ marginBottom: 12 }}>
                <Typography.Text strong>Ответ модели и эталон из имени файла</Typography.Text>
                <Typography.Text type="secondary" style={{ display: 'block', fontSize: 12 }}>год плавки не сравнивается</Typography.Text>
                <table className="compare" style={{ marginTop: 6, borderSpacing: '18px 4px' }}>
                  <thead>
                    <tr><th></th><th align="left">модель</th><th align="left">эталон</th><th></th></tr>
                  </thead>
                  <tbody>
                    {row('Плавка', rec.auto_heat, truth.heat)}
                    {row('Лист', rec.auto_sheet, truth.sheet)}
                  </tbody>
                </table>
              </div>
            )
          })()}
          <Typography.Text strong>Распознанные строки</Typography.Text>
          <pre className="lines">
            {rec.lines.map((l) => `${l.text}   (${l.confidence})`).join('\n') || '— текст не найден —'}
          </pre>
        </Card>
      )}
    </Space>
  )
}

export default function OcrApp() {
  return (
    <Shell
      title="Считывание маркировки"
      subtitle="Загрузите фото. Номера плавки и листа заполняются предварительно — сверьте их с изображением, при необходимости исправьте и подтвердите. Автоматическая регистрация без проверки оператором не предусмотрена."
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
