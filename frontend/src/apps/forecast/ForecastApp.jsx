import { useEffect, useMemo, useState } from 'react'
import { Button, Checkbox, DatePicker, Segmented } from 'antd'
import dayjs from 'dayjs'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import Shell from '../../Shell.jsx'
import { api, errorText, saveBlob } from '../../api.js'

const hhmm = (iso) => iso.slice(11, 16)
const fmt = (v, digits = 2) => (v == null ? '—' : Number(v).toFixed(digits).replace('.', ','))
const human = (iso) => dayjs(iso).format('D MMMM YYYY')
const SERIES = [
  { key: 'P_in', title: 'Давление на входе', color: '#0e6655' },
  { key: 'P_out', title: 'Давление на выходе', color: '#9a4a12' },
]
const GREY = '#7d8783'
const SPLIT_NOTE = {
  train: 'Эти сутки входили в обучение модели, поэтому ошибка за них не является независимой проверкой.',
  valid: 'Ноябрь 2023 года использовался для выбора настроек модели, в обучение он не входил.',
  test: 'Декабрь 2023 года в обучении и выборе настроек не участвовал, это независимая проверка.',
}

function mape(rows, key, factKey) {
  const pts = rows.filter((r) => r[factKey] > 0 && r[key] != null)
  if (!pts.length) return null
  return (100 * pts.reduce((s, r) => s + Math.abs(r[factKey] - r[key]) / r[factKey], 0)) / pts.length
}
const pairMean = (a, b) => (a == null || b == null ? a ?? b : (a + b) / 2)
const average = (rows, key) => rows.reduce((s, r) => s + r[key], 0) / rows.length

/** One pressure on its own scale: inlet and outlet differ by several units and would flatten each other. */
function PressureChart({ rows, series, showFact, showBaseline, onHover }) {
  const { key, title, color } = series
  const ticks = useMemo(() => {
    const keys = [key, showFact && `fact_${key}`, showBaseline && `baseline_${key}`].filter(Boolean)
    const values = rows.flatMap((r) => keys.map((k) => r[k]).filter((v) => v != null))
    const lo = Math.min(...values)
    const hi = Math.max(...values)
    const pad = Math.max(0.6, 0.25 * (hi - lo))
    // round steps, so that every grid line has an exact label
    const step = [0.5, 1, 2, 5, 10].find((v) => (hi - lo + 2 * pad) / v <= 6) ?? 20
    const first = Math.floor((lo - pad) / step)
    const last = Math.ceil((hi + pad) / step)
    return Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step)
  }, [rows, key, showFact, showBaseline])
  const tick = { fontSize: 13, fill: '#5b6561' }
  return (
    <div>
      <h2 style={{ marginBottom: 8 }}>{title}</h2>
      <div className="chart" role="img" aria-label={`${title}: прогноз на сутки, значения продублированы в таблице`}>
        <ResponsiveContainer>
          <LineChart data={rows} syncId="day" margin={{ top: 6, right: 24, bottom: 0, left: 0 }}
            onMouseMove={(e) => onHover(e?.activeLabel ?? null)} onMouseLeave={() => onHover(null)}>
            <CartesianGrid stroke="#e8ebe5" vertical={false} />
            <XAxis dataKey="t" tick={tick} tickLine={false} axisLine={{ stroke: '#c9cec7' }} />
            <YAxis domain={[ticks[0], ticks[ticks.length - 1]]} ticks={ticks} interval={0} tickFormatter={(v) => fmt(v, 1)} tick={tick} tickLine={false} axisLine={false} width={46} />
            <Tooltip formatter={(v) => fmt(v)} isAnimationActive={false}
              contentStyle={{ borderRadius: 6, border: '1px solid #c9cec7', fontSize: 14 }} />
            {showBaseline && <Line isAnimationActive={false} name="Как вчера" dataKey={`baseline_${key}`} stroke={GREY} strokeDasharray="2 4" strokeWidth={2} dot={false} />}
            {showFact && <Line isAnimationActive={false} name="Факт" dataKey={`fact_${key}`} stroke="#1b2321" strokeDasharray="7 4" strokeWidth={1.8} dot={false} connectNulls />}
            <Line isAnimationActive={false} name="Прогноз" dataKey={key} stroke={color} strokeWidth={2.6} dot={{ r: 3, fill: color }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function Figure({ label, value, suffix = '' }) {
  return (
    <div className="figure">
      <span>{label}</span>
      <b>{fmt(value)}{value == null ? '' : suffix}</b>
    </div>
  )
}

function Forecast() {
  const [stations, setStations] = useState([])
  const [station, setStation] = useState()
  const [date, setDate] = useState(dayjs('2023-12-01'))
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(null)
  const [quality, setQuality] = useState(null)
  const [show, setShow] = useState(['fact'])
  const [autoRun, setAutoRun] = useState(false)
  const [hover, setHover] = useState(null)
  const toggle = (name, on) => setShow((old) => (on ? [...old, name] : old.filter((v) => v !== name)))

  useEffect(() => {
    api.get('/v1/quality').then(({ data }) => setQuality(data)).catch(() => setQuality(null))
    api
      .get('/v1/stations')
      .then(({ data: list }) => {
        setStations(list)
        const q = new URLSearchParams(window.location.search)
        const first = list.find((s) => s.station === q.get('station'))?.station ?? list[0]?.station
        setStation(first)
        if (q.get('date')) setDate(dayjs(q.get('date')))
        if (q.get('run')) setAutoRun(true)
      })
      .catch(async (e) => setError(await errorText(e)))
  }, [])

  const range = useMemo(() => stations.find((s) => s.station === station), [stations, station])

  const run = async (nextStation = station, nextDate = date) => {
    setError('')
    setLoading(true)
    try {
      const { data: result } = await api.get('/v1/forecast', {
        params: { station: nextStation, date: nextDate.format('YYYY-MM-DD') },
      })
      setData(result)
    } catch (e) {
      setData(null)
      setError(await errorText(e))
    } finally {
      setLoading(false)
    }
  }

  // shareable link: /?station=КС-15&date=2023-12-01&run=1
  useEffect(() => {
    if (autoRun && station) {
      setAutoRun(false)
      run()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRun, station])

  // once a forecast is on screen, it always follows the selected station and day
  const changeStation = (next) => {
    setStation(next)
    if (data) run(next, date)
  }
  const changeDate = (next) => {
    if (!next) return
    setDate(next)
    if (data) run(station, next)
  }

  const csv = async () => {
    try {
      const params = { station: data.station, date: data.target_date }
      const { data: blob } = await api.get('/v1/forecast.csv', { params, responseType: 'blob' })
      saveBlob(blob, `forecast_${data.station}_${data.target_date}.csv`)
    } catch (e) {
      setError(await errorText(e))
    }
  }

  const rows = useMemo(
    () =>
      data?.rows.map((r, i) => ({
        ...r,
        t: hhmm(r.time),
        fact_P_in: data.actuals[i].P_in,
        fact_P_out: data.actuals[i].P_out,
      })) ?? [],
    [data],
  )
  const hasFact = rows.some((r) => r.fact_P_in != null || r.fact_P_out != null)
  const showFact = hasFact && show.includes('fact')
  const showBaseline = show.includes('baseline')
  const stationQuality = data && quality?.available ? quality.stations[data.station] : null
  // every day with a full seven-day history is available; training days are marked in the result
  const outOfRange = (d) =>
    !range || d.isBefore(dayjs(range.min_date), 'day') || d.isAfter(dayjs(range.max_date), 'day')

  return (
    <div className="stack">
      <div className="panel toolbar">
        <div className="field">
          <span className="label">Станция</span>
          <Segmented value={station} onChange={changeStation} options={stations.map((s) => s.station)} />
        </div>
        <div className="field">
          <label htmlFor="day">
            Сутки прогноза{range && `, ${dayjs(range.min_date).format('DD.MM.YYYY')}–${dayjs(range.max_date).format('DD.MM.YYYY')}`}
          </label>
          <div className="day-nav">
            <Button aria-label="Предыдущие сутки" onClick={() => changeDate(date.add(-1, 'day'))} disabled={outOfRange(date.add(-1, 'day'))}>←</Button>
            <DatePicker id="day" value={date} onChange={changeDate} format="DD.MM.YYYY" allowClear={false} disabledDate={outOfRange} style={{ width: 150 }} />
            <Button aria-label="Следующие сутки" onClick={() => changeDate(date.add(1, 'day'))} disabled={outOfRange(date.add(1, 'day'))}>→</Button>
          </div>
        </div>
        <Button type="primary" loading={loading} disabled={!station || !date} onClick={() => run()}>
          Рассчитать прогноз
        </Button>
        <Button onClick={csv} disabled={!data || loading}>Скачать CSV</Button>
      </div>

      {error && <div className="notice error" role="alert">{error}</div>}

      {!data && !error && (
        <div className="panel">
          <h2>Как получить прогноз</h2>
          <ol className="steps">
            <li>Выберите компрессорную станцию и сутки, на которые нужен план.</li>
            <li>Нажмите «Рассчитать прогноз». Появятся 12 значений с шагом два часа для входа и выхода.</li>
            <li>Скачайте CSV: файл открывается в Excel без настройки.</li>
          </ol>
        </div>
      )}

      {data && (
        <>
          <p className="muted">
            {data.station}, прогноз на {human(data.target_date)}. Рассчитан по измерениям до {data.issued_at.slice(11, 16)}{' '}
            {human(data.issued_at)} включительно. {SPLIT_NOTE[data.split]}
          </p>
          <div className="figures">
            <Figure label="Среднее на входе" value={average(rows, 'P_in')} />
            <Figure label="Среднее на выходе" value={average(rows, 'P_out')} />
            <Figure label="Ошибка модели за эти сутки" value={pairMean(mape(rows, 'P_in', 'fact_P_in'), mape(rows, 'P_out', 'fact_P_out'))} suffix=" %" />
            <Figure label="Ошибка способа «как вчера»" value={pairMean(mape(rows, 'baseline_P_in', 'fact_P_in'), mape(rows, 'baseline_P_out', 'fact_P_out'))} suffix=" %" />
            <Figure label="Ошибка модели за декабрь 2023" value={stationQuality?.mean} suffix=" %" />
          </div>

          <div className="forecast-grid">
            <div className="panel stack">
              <div className="legend">
                <span><i style={{ borderColor: SERIES[0].color }} /><i style={{ borderColor: SERIES[1].color, marginLeft: -5 }} />Прогноз</span>
                <Checkbox checked={showFact} disabled={!hasFact} onChange={(e) => toggle('fact', e.target.checked)}>
                  <i style={{ borderColor: '#1b2321', borderTopStyle: 'dashed' }} />Факт
                </Checkbox>
                <Checkbox checked={showBaseline} onChange={(e) => toggle('baseline', e.target.checked)}>
                  <i style={{ borderColor: GREY, borderTopStyle: 'dotted' }} />Как вчера
                </Checkbox>
              </div>
              {SERIES.map((series) => (
                <PressureChart key={series.key} rows={rows} series={series} showFact={showFact} showBaseline={showBaseline} onHover={setHover} />
              ))}
            </div>
            <div className="panel">
              <h2 style={{ marginBottom: 8 }}>Значения по часам</h2>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th>Время</th><th>Вход, прогноз</th><th>Вход, факт</th><th>Выход, прогноз</th><th>Выход, факт</th></tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.time} className={hover === r.t ? 'active' : ''}>
                        <td>{r.t}</td>
                        <td><b>{fmt(r.P_in)}</b></td>
                        <td>{fmt(r.fact_P_in)}</td>
                        <td><b>{fmt(r.P_out)}</b></td>
                        <td>{fmt(r.fact_P_out)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="muted" style={{ marginTop: 12 }}>
                Факт взят из истории для сравнения, модель его не видит. Единицы давления такие же, как в исходных файлах.
                Ошибка — среднее относительное отклонение от факта (MAPE).
              </p>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

export default function ForecastApp() {
  return (
    <Shell
      title="Прогноз давления на сутки"
      subtitle="Давление на входе и выходе компрессорной станции на следующие сутки, 12 значений с шагом два часа. Данные нужны для плана электропотребления."
    >
      <Forecast />
    </Shell>
  )
}
