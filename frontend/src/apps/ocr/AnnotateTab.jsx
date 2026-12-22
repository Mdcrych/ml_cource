import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Alert, App, Button, Checkbox, Flex, Input, Segmented, Select, Space, Tag, Typography } from 'antd'
import { api, errorText, saveBlob } from '../../api.js'

const ROLE = {
  heat: { label: 'Плавка', color: '#dc2626' },
  sheet: { label: 'Лист', color: '#2563eb' },
}
const STATUS = {
  new: { label: 'не размечено', color: 'default' },
  done: { label: 'размечено', color: 'success' },
  unreadable: { label: 'нечитаемое', color: 'error' },
  skipped: { label: 'пропущено', color: 'warning' },
}
const PAGE = 80

const turn = (box, [w, h]) => (box ? [w - box[2], h - box[3], w - box[0], h - box[1]] : null)
const inside = (box, x, y) => x >= box[0] && x <= box[2] && y >= box[1] && y <= box[3]
const area = (box) => (box[2] - box[0]) * (box[3] - box[1])

/** Block picture with the proposals (grey), the chosen rectangles and a drag-to-draw layer. */
function Board({ src, size, proposals, boxes, role, onPick, onDraw }) {
  const ref = useRef(null)
  const start = useRef(null)
  const [drag, setDrag] = useState(null)
  const point = (e) => {
    const r = ref.current.getBoundingClientRect()
    return [((e.clientX - r.left) / r.width) * size[0], ((e.clientY - r.top) / r.height) * size[1]]
  }
  const pct = (box) => ({
    left: `${(box[0] / size[0]) * 100}%`,
    top: `${(box[1] / size[1]) * 100}%`,
    width: `${((box[2] - box[0]) / size[0]) * 100}%`,
    height: `${((box[3] - box[1]) / size[1]) * 100}%`,
  })
  const down = (e) => {
    start.current = point(e)
    setDrag(null)
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  const move = (e) => {
    if (!start.current) return
    const [x, y] = point(e)
    const [sx, sy] = start.current
    setDrag([Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)])
  }
  const up = (e) => {
    if (!start.current) return
    const [x, y] = point(e)
    const [sx, sy] = start.current
    start.current = null
    setDrag(null)
    if (Math.hypot(x - sx, y - sy) < 6) {
      const hit = proposals.filter((p) => inside(p.box, x, y)).sort((a, b) => area(a.box) - area(b.box))[0]
      if (hit) onPick(hit.box)
    } else {
      onDraw([Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)].map(Math.round))
    }
  }
  return (
    <div
      ref={ref}
      style={{ position: 'relative', width: '100%', aspectRatio: `${size[0]} / ${size[1]}`, touchAction: 'none', userSelect: 'none', cursor: 'crosshair', background: '#222' }}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
    >
      <img src={src} alt="Блок маркировки" draggable={false} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }} />
      {proposals.map((p) => (
        <div key={p.id} style={{ position: 'absolute', ...pct(p.box), border: '1px dashed rgba(255,255,255,.55)', pointerEvents: 'none' }} />
      ))}
      {Object.entries(boxes).map(([name, box]) =>
        box ? (
          <div key={name} style={{ position: 'absolute', ...pct(box), border: `3px solid ${ROLE[name].color}`, pointerEvents: 'none' }}>
            <span style={{ position: 'absolute', left: -3, top: -24, background: ROLE[name].color, color: '#fff', fontSize: 12, padding: '1px 6px' }}>{ROLE[name].label}</span>
          </div>
        ) : null,
      )}
      {drag && <div style={{ position: 'absolute', ...pct(drag), border: `2px solid ${ROLE[role].color}`, background: 'rgba(255,255,255,.12)', pointerEvents: 'none' }} />}
    </div>
  )
}

/** Whole frame; drag a rectangle around the marking to cut the block from there (when the automatic cut misses). */
function FramePicker({ src, size, region, crop, onCrop }) {
  const ref = useRef(null)
  const start = useRef(null)
  const [drag, setDrag] = useState(null)
  const point = (e) => {
    const r = ref.current.getBoundingClientRect()
    return [((e.clientX - r.left) / r.width) * size[0], ((e.clientY - r.top) / r.height) * size[1]]
  }
  const pct = (b) => ({
    left: `${(b[0] / size[0]) * 100}%`, top: `${(b[1] / size[1]) * 100}%`,
    width: `${((b[2] - b[0]) / size[0]) * 100}%`, height: `${((b[3] - b[1]) / size[1]) * 100}%`,
  })
  const rect = (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])]
  return (
    <div
      ref={ref}
      style={{ position: 'relative', maxWidth: 700, aspectRatio: `${size[0]} / ${size[1]}`, cursor: 'crosshair', touchAction: 'none', userSelect: 'none' }}
      onPointerDown={(e) => { start.current = point(e); e.currentTarget.setPointerCapture(e.pointerId) }}
      onPointerMove={(e) => { if (start.current) setDrag(rect(start.current, point(e))) }}
      onPointerUp={(e) => {
        if (!start.current) return
        const box = rect(start.current, point(e))
        start.current = null
        setDrag(null)
        if (box[2] - box[0] > 30 && box[3] - box[1] > 30) onCrop(box.map(Math.round))
      }}
    >
      <img src={src} alt="Исходное фото" draggable={false} style={{ width: '100%', height: '100%', display: 'block', pointerEvents: 'none' }} />
      {region && <div style={{ position: 'absolute', ...pct(region), border: '2px solid #16a34a', pointerEvents: 'none' }} />}
      {crop && <div style={{ position: 'absolute', ...pct(crop), border: '3px solid #f59e0b', pointerEvents: 'none' }} />}
      {drag && <div style={{ position: 'absolute', ...pct(drag), border: '2px solid #f59e0b', background: 'rgba(255,255,255,.15)', pointerEvents: 'none' }} />}
    </div>
  )
}

const HELP = (
  <ul style={{ margin: 0, paddingLeft: 18 }}>
    <li><b>Плавка</b>: строка вида <code>2023-В203518</code> (формат A), <code>2023-Z32214</code> (B), <code>2023-V30594</code> (C). Рамка вокруг всех символов плавки.</li>
    <li><b>Лист</b>: формат A — отдельная строка из 9 цифр, например <code>190302000</code>. Форматы B и C — короткое число (1–2 цифры, например <code>1</code> или <code>7</code>) в конце той же строки, что и плавка, правее неё. Рамка только вокруг него, плавка в неё не входит.</li>
    <li>Рамка плотно по символам, с запасом несколько пикселей. Не видно символов — снимите галочку «читается».</li>
    <li>Блок показал не то (ролики, железо) — включите «показать исходное фото» и обведите область с точками, блок пересоберётся. Текст вверх ногами — «Повернуть на 180°». Текст набок или под неверным углом — «Поворот определён неверно».</li>
  </ul>
)

export default function AnnotateTab() {
  const { message } = App.useApp()
  const [filters, setFilters] = useState({ split: 'train', format: '', status: 'new', queue: '', reverse: false })
  const [list, setList] = useState({ items: [], total: 0, counts: null })
  const [file, setFile] = useState(null)
  const [item, setItem] = useState(null)
  const [role, setRole] = useState('heat')
  const [boxes, setBoxes] = useState({ heat: null, sheet: null })
  const [ok, setOk] = useState({ heat: true, sheet: true })
  const [flip, setFlip] = useState(0)
  const [notes, setNotes] = useState('')
  const [showFrame, setShowFrame] = useState(false)
  const [crop, setCrop] = useState(null) // x0, y0, x1, y1 on the original picture
  const [angle, setAngle] = useState(null) // block rotation in degrees (counter-clockwise), the operator's or the automatic one
  const [angleSet, setAngleSet] = useState(false) // true when the operator changed it (then it is sent explicitly)
  const [showHelp, setShowHelp] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [version, setVersion] = useState(0)

  const query = useCallback(
    (offset) => api.get('/v1/annot/items', { params: { ...filters, offset, limit: PAGE } }).then(({ data }) => data),
    [filters],
  )
  const reload = useCallback(async () => {
    try {
      setList(await query(0))
    } catch (e) {
      setError(await errorText(e))
    }
  }, [query])
  useEffect(() => {
    reload()
  }, [reload])

  const more = async () => {
    const data = await query(list.items.length)
    setList((old) => ({ ...data, items: [...old.items, ...data.items] }))
  }

  const open = useCallback(async (name, wantedFlip, wantedCrop, wantedAngle) => {
    setError('')
    try {
      let useCrop = wantedCrop ?? null
      let useAngle = wantedAngle ?? null
      if (wantedCrop === undefined && name !== file) {  // a photo opened from the queue: restore what was saved for it
        const saved = (await api.get('/v1/annot/item', { params: { file: name } })).data.saved
        useCrop = saved?.crop ?? null
        useAngle = saved?.angle ?? null
      } else if (wantedCrop === undefined) {
        useCrop = crop
        useAngle = angleSet ? angle : null
      }
      const { data } = await api.get('/v1/annot/item', {
        params: { file: name, ...(wantedFlip === undefined ? {} : { flip: wantedFlip }), ...(useCrop ? { crop: useCrop.join(',') } : {}), ...(useAngle !== null ? { angle: useAngle } : {}) },
      })
      setAngle(data.angle)
      setAngleSet(useAngle !== null)
      setCrop(useCrop)
      setFile(name)
      setItem(data)
      setFlip(data.flip)
      setVersion((v) => v + 1)
      const saved = data.saved
      const sug = data.suggestion
      const pick = (field) => (sug?.[field] ? data.proposals.find((p) => p.id === sug[field].index)?.box ?? null : null)
      if (saved && saved.flip === data.flip) {
        setBoxes({ heat: saved.heat_box, sheet: saved.sheet_box })
        setOk({ heat: saved.heat_readable, sheet: saved.sheet_readable })
        setNotes(saved.notes || '')
      } else {
        setBoxes({ heat: pick('heat'), sheet: pick('sheet') })
        setOk({ heat: true, sheet: true })
        setNotes('')
      }
      setRole('heat')
    } catch (e) {
      setError(await errorText(e))
    }
  }, [file, crop, angle, angleSet])

  // deep link: #annotate:3 opens the fourth photo of the queue
  const deepLink = useRef(window.location.hash.match(/^#annotate:(\d+)$/))
  useEffect(() => {
    if (deepLink.current && list.items.length) {
      const target = list.items[Number(deepLink.current[1])]
      deepLink.current = null
      if (target) open(target.file)
    }
  }, [list.items, open])

  const index = useMemo(() => list.items.findIndex((i) => i.file === file), [list.items, file])
  const go = useCallback(
    (step) => {
      const next = list.items[index + step] ?? (index < 0 ? list.items[0] : null)
      if (next) open(next.file)
    },
    [index, list.items, open],
  )

  // turn the block by 180 degrees and keep the operator's rectangles (turned with it)
  const flipAndKeep = async () => {
    if (!item) return
    const kept = { heat: turn(boxes.heat, item.size), sheet: turn(boxes.sheet, item.size) }
    await open(file, flip ? 0 : 1, crop, angleSet ? angle : null)
    setBoxes(kept)
  }

  const save = useCallback(
    async (status = 'done', extra = {}) => {
      if (!item) return
      setBusy(true)
      try {
        await api.post('/v1/annot/save', {
          file,
          status,
          flip,
          heat: { readable: ok.heat, box: ok.heat ? boxes.heat : null },
          sheet: { readable: ok.sheet, box: ok.sheet ? boxes.sheet : null },
          notes,
          crop,
          angle: angleSet ? angle : null,
          ...extra,
        })
        message.success(STATUS[status].label)
        await reload()
        const next = list.items[index + 1]
        if (next) open(next.file)
        else setItem(null)
      } catch (e) {
        setError(await errorText(e))
      } finally {
        setBusy(false)
      }
    },
    [item, file, flip, crop, angle, angleSet, ok, boxes, notes, message, reload, list.items, index, open],
  )

  const reset = async () => {
    await api.delete('/v1/annot/item', { params: { file } })
    await reload()
    open(file, undefined, null, null)
  }
  const exportAll = async () => {
    const { data } = await api.get('/v1/annot/export', { responseType: 'blob' })
    saveBlob(data, 'annotations.jsonl')
  }

  useEffect(() => {
    const onKey = (e) => {
      if (['INPUT', 'TEXTAREA'].includes(e.target.tagName) || e.ctrlKey || e.metaKey) return
      const k = e.key.toLowerCase()
      if (k === 'enter') save('done')
      else if (k === 'u') save('unreadable')
      else if (k === 's') save('skipped')
      else if (k === 'r') save('skipped', { rotation_wrong: true })
      else if (k === 'f' && item) flipAndKeep()
      else if (k === '1') setRole('heat')
      else if (k === '2') setRole('sheet')
      else if (k === 'z') setBoxes((b) => ({ ...b, [role]: null }))
      else if (k === 'arrowright') go(1)
      else if (k === 'arrowleft') go(-1)
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const setBox = (box) => setBoxes((b) => ({ ...b, [role]: box }))
  const sug = item?.suggestion
  const applySuggestion = () => {
    const pick = (f) => (sug?.[f] ? item.proposals.find((p) => p.id === sug[f].index)?.box ?? null : null)
    setBoxes({ heat: pick('heat'), sheet: pick('sheet') })
  }
  const counts = list.counts

  return (
    <Flex gap={14} align="start" wrap>
      {/* queue */}
      <div style={{ width: 300, flex: '0 0 300px', display: 'flex', flexDirection: 'column', gap: 8 }}>
        <Flex gap={6} wrap>
          <Select size="small" style={{ width: 150 }} value={filters.queue} onChange={(v) => setFilters({ ...filters, queue: v })}
            options={[{ value: 'hard', label: 'совсем не прочитаны' }, { value: 'suspicious', label: 'любая ошибка модели' }, { value: '', label: 'все фото' }]} />
          <Select size="small" style={{ width: 118 }} value={filters.reverse} onChange={(v) => setFilters({ ...filters, reverse: v })}
            options={[{ value: false, label: 'с начала' }, { value: true, label: 'с конца' }]} />
          <Select size="small" style={{ width: 92 }} value={filters.split} onChange={(v) => setFilters({ ...filters, split: v })}
            options={[{ value: '', label: 'все' }, { value: 'train', label: 'обуч.' }, { value: 'test', label: 'тест' }]} />
          <Select size="small" style={{ width: 72 }} value={filters.format} onChange={(v) => setFilters({ ...filters, format: v })}
            options={[{ value: '', label: 'все' }, { value: 'A', label: 'A' }, { value: 'B', label: 'B' }, { value: 'C', label: 'C' }]} />
          <Select size="small" style={{ width: 118 }} value={filters.status} onChange={(v) => setFilters({ ...filters, status: v })}
            options={[{ value: '', label: 'любой статус' }, ...Object.entries(STATUS).map(([value, s]) => ({ value, label: s.label })), { value: 'rotation', label: 'поворот неверный' }]} />
        </Flex>
        {counts && (
          <Typography.Text type="secondary" style={{ fontSize: 13 }}>
            модель проверила {counts.checked} из {counts.all}: верно читает {counts.read_ok}, ошибается {counts.suspicious}. Размечено {counts.done}, нечитаемых {counts.unreadable}, пропущено {counts.skipped}, с неверным поворотом {counts.rotation}
          </Typography.Text>
        )}
        <div style={{ maxHeight: 640, overflowY: 'auto', border: '1px solid #ddd', borderRadius: 4, background: '#fff' }}>
          {list.items.map((i) => (
            <div
              key={i.file}
              onClick={() => open(i.file)}
              style={{ padding: '5px 8px', cursor: 'pointer', background: i.file === file ? '#e6f0fa' : undefined, borderBottom: '1px solid #f0f0f0', fontFamily: 'monospace', fontSize: 13 }}
            >
              <Tag style={{ marginRight: 6 }}>{i.format}</Tag>
              <span>{i.heat.replace(/^2023-/, '')}</span> · <span>{i.sheet}</span>
              {i.pred_heat !== undefined && (
                <div style={{ color: '#888', fontSize: 12 }}>модель: {i.pred_heat.replace(/^2023-/, '') || '—'} · {i.pred_sheet || '—'}</div>
              )}{' '}
              <Tag color={STATUS[i.status].color} style={{ marginLeft: 4, fontSize: 11 }}>{STATUS[i.status].label}</Tag>
            </div>
          ))}
          {list.items.length === 0 && <div style={{ padding: 12, color: '#777' }}>В этой выборке пусто</div>}
          {list.items.length < list.total && (
            <Button type="link" block onClick={more}>Ещё ({list.total - list.items.length})</Button>
          )}
        </div>
        <Button onClick={exportAll}>Скачать разметку (JSONL)</Button>
      </div>

      {/* workspace */}
      <div style={{ flex: '1 1 560px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: 10 }}>
        {error && <Alert type="error" showIcon message={error} closable onClose={() => setError('')} />}
        {!item && <Alert type="info" showIcon message="Выберите фото слева. Блок текста откроется с готовыми предложениями." />}
        {item && (
          <>
            <Flex gap={10} wrap align="center">
              <Tag color={STATUS[item.status].color}>{STATUS[item.status].label}</Tag>
              <Typography.Text strong style={{ fontFamily: 'monospace', fontSize: 17 }}>{item.heat}</Typography.Text>
              <Typography.Text strong style={{ fontFamily: 'monospace', fontSize: 17 }}>лист {item.sheet}</Typography.Text>
              <Tag>формат {item.format}</Tag>
              <Tag>{item.split === 'test' ? 'тест' : 'обучение'}</Tag>
              <Typography.Text type="secondary" style={{ fontSize: 13 }}>эталон из имени файла</Typography.Text>
              {item.triage && (
                <Typography.Text style={{ fontSize: 13, color: '#b45309' }}>
                  модель прочитала: {item.triage.pred_heat || '—'} · {item.triage.pred_sheet || '—'}
                </Typography.Text>
              )}
            </Flex>
            <Flex gap={8} wrap align="center">
              <Segmented value={role} onChange={setRole} options={[{ value: 'heat', label: '1 · рамка плавки' }, { value: 'sheet', label: '2 · рамка листа' }]} />
              <Button onClick={() => setBox(null)} disabled={!boxes[role]}>Убрать рамку (Z)</Button>
              <Button onClick={flipAndKeep}>Повернуть на 180° (F){flip ? ' · повёрнуто' : ''}</Button>
              {sug && <Button onClick={applySuggestion}>Предложение модели</Button>}
              <Checkbox checked={showFrame} onChange={(e) => setShowFrame(e.target.checked)}>показать исходное фото</Checkbox>
              <Button onClick={() => setShowHelp(!showHelp)}>Как размечать</Button>
            </Flex>
            {angle !== null && (
              <Flex gap={6} wrap align="center">
                <Typography.Text type="secondary">Угол блока: {angle.toFixed(1)}°{angleSet ? ' (ваш)' : ' (авто)'}</Typography.Text>
                {[['↺ 90°', 90], ['↺ 10°', 10], ['↺ 2°', 2], ['↻ 2°', -2], ['↻ 10°', -10], ['↻ 90°', -90]].map(([label, d]) => (
                  <Button key={label} size="small" onClick={() => open(file, flip, crop, (((angle + d) % 360) + 360) % 360)}>{label}</Button>
                ))}
                {angleSet && <Button size="small" onClick={() => open(file, flip, crop, null)}>авто</Button>}
              </Flex>
            )}
            {showHelp && <Alert type="info" message={HELP} />}
            <Board
              key={version}
              src={`/v1/annot/block?file=${encodeURIComponent(file)}&flip=${flip}${crop ? `&crop=${crop.join(',')}` : ''}${angleSet ? `&angle=${angle}` : ''}`}
              size={item.size}
              proposals={item.proposals}
              boxes={boxes}
              role={role}
              onPick={setBox}
              onDraw={setBox}
            />
            <Typography.Text type="secondary" style={{ fontSize: 13 }}>
              Клик по пунктирной рамке выбирает её для «{ROLE[role].label}». Если рамка не подходит, обведите нужное место мышью.
              {sug && ` Модель предлагает: плавка ${sug.heat.score === null ? '' : `(оценка ${sug.heat.score})`}, лист${sug.flip ? ', текст перевёрнут' : ''}.`}
            </Typography.Text>
            {showFrame && (
              <>
                <FramePicker src={`/v1/annot/original?file=${encodeURIComponent(file)}`} size={item.original.size} region={item.original.region} crop={crop}
                  onCrop={(box) => open(file, 0, box, null)} />
                <Space>
                  <Typography.Text type="secondary" style={{ fontSize: 13 }}>Обведите область с точками (с запасом по краям): блок пересоберётся из неё. Зелёная рамка — автоматический выбор.</Typography.Text>
                  {crop && <Button size="small" onClick={() => open(file, 0, null, null)}>Вернуть автоматическую область</Button>}
                </Space>
              </>
            )}
            <Flex gap={16} wrap align="center">
              <Checkbox checked={ok.heat} onChange={(e) => setOk({ ...ok, heat: e.target.checked })}>плавка читается</Checkbox>
              <Checkbox checked={ok.sheet} onChange={(e) => setOk({ ...ok, sheet: e.target.checked })}>лист читается</Checkbox>
              <Input style={{ width: 260 }} placeholder="заметка (необязательно)" value={notes} onChange={(e) => setNotes(e.target.value)} />
            </Flex>
            <Space wrap>
              <Button type="primary" size="large" loading={busy} onClick={() => save('done')}>Сохранить и дальше (Enter)</Button>
              <Button danger size="large" loading={busy} onClick={() => save('unreadable')}>Нечитаемое фото (U)</Button>
              <Button size="large" loading={busy} onClick={() => save('skipped')}>Пропустить (S)</Button>
              <Button size="large" loading={busy} onClick={() => save('skipped', { rotation_wrong: true })}>Поворот определён неверно (R)</Button>
              <Button size="large" onClick={() => go(-1)}>←</Button>
              <Button size="large" onClick={() => go(1)}>→</Button>
              {item.status !== 'new' && <Button onClick={reset}>Сбросить разметку</Button>}
            </Space>
          </>
        )}
      </div>
    </Flex>
  )
}
