import { useEffect, useMemo, useState } from 'react'
import { Alert, Button, Card, Checkbox, Col, DatePicker, Descriptions, Flex, Row, Segmented, Space, Statistic, Table, Typography } from 'antd'
import dayjs from 'dayjs'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import Shell from '../../Shell.jsx'
import { api, errorText, saveBlob } from '../../api.js'

const hhmm = (iso) => iso.slice(11, 16)
const fmt = (v) => (v == null ? '—' : Number(v).toFixed(2))
const COLORS = { in: '#285f8f', out: '#8a5a2b' }

function mape(rows, key, factKey) {
  const pts = rows.filter((r) => r[factKey] > 0 && r[key] != null)
  if (!pts.length) return null
  return (100 * pts.reduce((s, r) => s + Math.abs(r[factKey] - r[key]) / r[factKey], 0)) / pts.length
}

function Forecast() {
  const [stations, setStations] = useState([])
  const [station, setStation] = useState()
  const [date, setDate] = useState(dayjs('2023-12-01'))
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(null)
  const [quality, setQuality] = useState(null)
  const [show, setShow] = useState(['fact', 'baseline'])
  const [autoRun, setAutoRun] = useState(false)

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
  const params = { station, date: date?.format('YYYY-MM-DD') }

  const run = async (nextDate = date) => {
    setError('')
    setLoading(true)
    try {
      const { data: result } = await api.get('/v1/forecast', {
        params: { station, date: nextDate.format('YYYY-MM-DD') },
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

  const shift = (days) => {
    const next = date.add(days, 'day')
    setDate(next)
    run(next)
  }

  const csv = async () => {
    try {
      const { data: blob } = await api.get('/v1/forecast.csv', { params, responseType: 'blob' })
      saveBlob(blob, `forecast_${station}_${params.date}.csv`)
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
        // относительная ошибка прогноза в точке, % (только где есть факт)
        err_in:
          data.actuals[i].P_in > 0 ? (Math.abs(r.P_in - data.actuals[i].P_in) / data.actuals[i].P_in) * 100 : null,
        err_out:
          data.actuals[i].P_out > 0 ? (Math.abs(r.P_out - data.actuals[i].P_out) / data.actuals[i].P_out) * 100 : null,
      })) ?? [],
    [data],
  )
  const hasFact = rows.some((r) => r.fact_P_in != null)
  const stationQuality = quality?.available ? quality.stations[station] : null
  // training dates (up to and including train_end_date) are not available for the forecast
  const outOfRange = (d) =>
    !range || d.isBefore(dayjs(range.train_end_date).add(1, 'day'), 'day') || d.isAfter(dayjs(range.max_date), 'day')

  const columns = [
    { title: 'Время', dataIndex: 't', width: 80 },
    { title: 'Давление на входе (прогноз)', dataIndex: 'P_in', align: 'right', render: (v) => <b>{fmt(v)}</b> },
    { title: 'Давление на выходе (прогноз)', dataIndex: 'P_out', align: 'right', render: (v) => <b>{fmt(v)}</b> },
    { title: 'Давление на входе (факт)', dataIndex: 'fact_P_in', align: 'right', render: fmt },
    { title: 'Давление на выходе (факт)', dataIndex: 'fact_P_out', align: 'right', render: fmt },
  ]

  // axis margin: half of the visible range is left above and below the curve, so that the
  // daily fluctuation does not visually "swell"; bounds are rounded outward to 0.5
  const yDomain = useMemo(() => {
    const keys = ['P_in', 'P_out', 'fact_P_in', 'fact_P_out']
    if (show.includes('baseline')) keys.push('baseline_P_in', 'baseline_P_out')
    const values = rows.flatMap((r) => keys.map((k) => r[k]).filter((v) => v != null))
    if (!values.length) return ['auto', 'auto']
    const lo = Math.min(...values)
    const hi = Math.max(...values)
    const pad = Math.max(1.5, 0.5 * (hi - lo))
    return [Math.floor((lo - pad) * 2) / 2, Math.ceil((hi + pad) * 2) / 2]
  }, [rows, show])

  const stat = (title, value, suffix) => (
    <Col flex="1 1 185px">
      <Card size="small" variant="borderless" style={{ height: '100%' }} styles={{ body: { padding: '8px 12px' } }}>
        <Statistic
          title={<span style={{ display: 'block', minHeight: 44, lineHeight: '20px' }}>{title}</span>}
          value={value ?? '—'}
          precision={value == null ? undefined : 2}
          suffix={value == null ? '' : suffix}
        />
      </Card>
    </Col>
  )

  return (
    <Space direction="vertical" size={16} style={{ width: '100%' }}>
      <Card variant="borderless">
        <Flex gap={16} wrap align="center">
          <Segmented
            value={station}
            onChange={setStation}
            options={stations.map((s) => s.station)}
            size="large"
          />
          <Space.Compact>
            <Button onClick={() => shift(-1)} disabled={!data || outOfRange(date.add(-1, 'day'))}>Предыдущая</Button>
            <DatePicker value={date} onChange={(d) => d && setDate(d)} allowClear={false} disabledDate={outOfRange} style={{ width: 150 }} />
            <Button onClick={() => shift(1)} disabled={!data || outOfRange(date.add(1, 'day'))}>Следующая</Button>
          </Space.Compact>
          <Button type="primary" size="large" loading={loading} disabled={!station || !date} onClick={() => run()}>
            Рассчитать прогноз
          </Button>
          <Button size="large" onClick={csv} disabled={!data}>
            CSV
          </Button>
        </Flex>
      </Card>

      {error && <Alert type="error" showIcon message={error} />}

      {data && (
        <>
          <Card variant="borderless">
            <Descriptions size="small" column={{ xs: 1, sm: 2, md: 4 }}>
              <Descriptions.Item label="Станция">{data.station}</Descriptions.Item>
              <Descriptions.Item label="Прогноз на">{data.target_date}</Descriptions.Item>
              <Descriptions.Item label="Момент выпуска">{data.issued_at.replace('T', ' ')}</Descriptions.Item>
            </Descriptions>
          </Card>

          <Row gutter={[12, 12]}>
            {stat('Среднее давление на входе (прогноз)', rows.reduce((s, r) => s + r.P_in, 0) / rows.length)}
            {stat('Среднее давление на выходе (прогноз)', rows.reduce((s, r) => s + r.P_out, 0) / rows.length)}
            {hasFact && stat('MAPE модели за день', (mape(rows, 'P_in', 'fact_P_in') + mape(rows, 'P_out', 'fact_P_out')) / 2, '%')}
            {hasFact && stat('MAPE «как вчера»', (mape(rows, 'baseline_P_in', 'fact_P_in') + mape(rows, 'baseline_P_out', 'fact_P_out')) / 2, '%')}
            {stationQuality && (
              <Col flex="1 1 185px">
                <Card size="small" variant="borderless" style={{ height: '100%' }} styles={{ body: { padding: '8px 12px' } }}>
                  <Statistic
                    title="MAPE модели за декабрь (тест)"
                    value={stationQuality.mean}
                    precision={2}
                    suffix="%"
                  />
                </Card>
              </Col>
            )}
          </Row>

          <Card variant="borderless" title="Прогноз на сутки (шаг 2 часа)"
            extra={
              <Checkbox.Group
                value={show}
                onChange={setShow}
                options={[
                  { value: 'fact', label: 'Факт' },
                  { value: 'baseline', label: '«Как вчера»' },
                  { value: 'error', label: 'Ошибка модели' },
                ]}
              />
            }
          >
            <div style={{ width: '100%', height: 340 }}>
              <ResponsiveContainer>
                <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke="#eef1f7" vertical={false} />
                  <XAxis dataKey="t" tick={{ fontSize: 12, fill: '#64748b' }} tickLine={false} axisLine={{ stroke: '#e2e8f0' }} />
                  <YAxis domain={yDomain} tickFormatter={(v) => Number(v).toFixed(1)} tick={{ fontSize: 12, fill: '#64748b' }} tickLine={false} axisLine={false} width={46} />
                  {show.includes('error') && hasFact && (
                    <YAxis
                      yAxisId="err"
                      orientation="right"
                      domain={[() => 0, (max) => Math.ceil(max + 0.5)]}
                      tickFormatter={(v) => `${v}%`}
                      tick={{ fontSize: 12, fill: '#b91c1c' }}
                      tickLine={false}
                      axisLine={false}
                      width={46}
                    />
                  )}
                  <Tooltip
                    formatter={(v) => (v == null ? '—' : Number(v).toFixed(2))}
                    contentStyle={{ borderRadius: 4, border: '1px solid #d9d9d9', boxShadow: 'none' }}
                  />
                  <Legend iconType="plainline" />
                  <Line isAnimationActive={false} name="Давление на входе (прогноз)" dataKey="P_in" stroke={COLORS.in} strokeWidth={2.5} dot={{ r: 3 }} />
                  <Line isAnimationActive={false} name="Давление на выходе (прогноз)" dataKey="P_out" stroke={COLORS.out} strokeWidth={2.5} dot={{ r: 3 }} />
                  {show.includes('fact') && hasFact && (
                    <Line isAnimationActive={false} name="Давление на входе (факт)" dataKey="fact_P_in" stroke={COLORS.in} strokeDasharray="6 4" strokeWidth={1.8} dot={false} connectNulls />
                  )}
                  {show.includes('fact') && hasFact && (
                    <Line isAnimationActive={false} name="Давление на выходе (факт)" dataKey="fact_P_out" stroke={COLORS.out} strokeDasharray="6 4" strokeWidth={1.8} dot={false} connectNulls />
                  )}
                  {show.includes('baseline') && (
                    <Line isAnimationActive={false} name="Вход «как вчера»" dataKey="baseline_P_in" stroke="#94a3b8" strokeWidth={1.5} dot={false} />
                  )}
                  {show.includes('baseline') && (
                    <Line isAnimationActive={false} name="Выход «как вчера»" dataKey="baseline_P_out" stroke="#cbd5e1" strokeWidth={1.5} dot={false} />
                  )}
                  {show.includes('error') && hasFact && (
                    <Line isAnimationActive={false} yAxisId="err" name="Ошибка входа, %" dataKey="err_in" stroke="#dc2626" strokeDasharray="2 3" strokeWidth={1.6} dot={false} connectNulls />
                  )}
                  {show.includes('error') && hasFact && (
                    <Line isAnimationActive={false} yAxisId="err" name="Ошибка выхода, %" dataKey="err_out" stroke="#ea580c" strokeDasharray="2 3" strokeWidth={1.6} dot={false} connectNulls />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card variant="borderless">
            <Table size="small" pagination={false} rowKey="time" columns={columns} dataSource={rows} />
            <Typography.Paragraph type="secondary" style={{ margin: '12px 0 0' }}>
              Факт показан только для сравнения с историей и не используется моделью. Единицы давления — как в исходных файлах.
            </Typography.Paragraph>
          </Card>
        </>
      )}
    </Space>
  )
}

export default function ForecastApp() {
  return (
    <Shell
      title="Прогноз входного и выходного давления"
      subtitle="12 точек на следующие сутки с шагом два часа. Вход модели — только измерения не позднее 22:00 предыдущего дня."
    >
      <Forecast />
    </Shell>
  )
}
