import { useEffect, useMemo, useState } from 'react'
import { Alert, App, Button, Card, Empty, Flex, Input, Progress, Radio, Space, Tag, Tooltip, Typography } from 'antd'
import Shell from '../../Shell.jsx'
import { api, errorText, saveBlob } from '../../api.js'

const NONE = '__none__'
const UNKNOWN = 'не определено'
const EXAMPLES = ['труба бесшовная 219х8 К52', 'Труба обсадная ОТТМ-245х7,9-Д ГОСТ 632-80 А', 'труба электросварная группа 2 168х8 К50']

/** Характеристики запроса, по которым ни один кандидат не совпал (в справочнике точных нет). */
function missingMatches(result) {
  const out = []
  if (!result?.candidates?.length) return out
  const known = (f) => result.query_specs?.[f] && result.query_specs[f] !== UNKNOWN
  const noneMatch = (f) => result.candidates.every((c) => c.comparison?.find((r) => r.field === f)?.status !== 'match')
  if (known('steel') && noneMatch('steel'))
    out.push(`с маркой / группой прочности «${result.query_specs.steel}»`)
  if (known('diameter') && noneMatch('diameter')) out.push(`с диаметром ${result.query_specs.diameter} мм`)
  return out
}

/** Status of one characteristic as the user should read it. */
function statusOf(row) {
  const q = row.query === UNKNOWN
  const c = row.candidate === UNKNOWN
  if (q && c)
    return {
      kind: 'none',
      tag: <Tag>не указано в обоих</Tag>,
      hint: 'Ни в запросе, ни в позиции справочника значение не указано — расхождения нет.',
    }
  if (q || c)
    return {
      kind: 'unknown',
      tag: <Tag color="warning">не определено</Tag>,
      hint: `Значение указано только ${q ? 'в позиции справочника' : 'в запросе'} — проверьте вручную.`,
    }
  if (row.status === 'match') return { kind: 'match', tag: <Tag color="success">совпадает</Tag> }
  return { kind: 'differ', tag: <Tag color="error">различается</Tag> }
}

function Specs({ rows }) {
  return (
    <div className="specs">
      <div className="spec-row head">
        <span>Характеристика</span>
        <span>Запрос</span>
        <span>Кандидат</span>
        <span />
      </div>
      {rows.map((row) => {
        const s = statusOf(row)
        const dash = (v) => (v === UNKNOWN ? <Typography.Text type="secondary">—</Typography.Text> : <b>{v}</b>)
        return (
          <div key={row.field} className={`spec-row ${s.kind}`}>
            <span className="spec-label">{row.label}</span>
            <span>{dash(row.query)}</span>
            <span>{dash(row.candidate)}</span>
            <span>{s.hint ? <Tooltip title={s.hint}>{s.tag}</Tooltip> : s.tag}</span>
          </div>
        )
      })}
    </div>
  )
}

function Candidate({ c, index, selected }) {
  return (
    <Card size="small" className={`cand ${selected ? 'selected' : ''}`} variant="outlined">
      <div className="cand-head">
        <Radio value={c.id} />
        <span className="rank">{index + 1}</span>
        <div className="cand-name">
          {c.name}
          <div className="cand-src">
            {c.id} · {c.sources.slice(0, 2).map((s) => `${s.file} → ${s.sheet}, строка ${s.row}`).join('; ')}
            {c.sources.length > 2 && ` и ещё ${c.sources.length - 2}`}
          </div>
        </div>
        <Tooltip title="Консенсус источников поиска (RRF): 100 — кандидат в первых строках у всех источников ранжирования.">
          <Progress type="circle" size={52} percent={Math.round(c.score)} strokeColor="#285f8f" format={(p) => p} />
        </Tooltip>
      </div>
      <Specs rows={c.comparison} />
    </Card>
  )
}

function Search() {
  const { message } = App.useApp()
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [pick, setPick] = useState(null)

  const search = async (text = query) => {
    setError('')
    if (!text.trim()) {
      setError('Запрос пуст: введите описание нужной позиции')
      setResult(null)
      return
    }
    setLoading(true)
    try {
      const { data } = await api.post('/v1/search', { query: text })
      setResult(data)
      setPick(null)
    } catch (e) {
      setError(await errorText(e))
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  // shareable link: /?q=текст запроса
  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get('q')
    if (q) {
      setQuery(q)
      search(q)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const exportCsv = async () => {
    const none = pick === NONE
    try {
      const { data } = await api.post(
        '/v1/export',
        {
          query: result.query,
          candidates: result.candidates.map(({ id, name, score }) => ({ id, name, score })),
          decision: none ? 'none_suitable' : 'selected',
          selected_id: none ? null : pick,
        },
        { responseType: 'blob' },
      )
      saveBlob(data, 'search_decision.csv')
      message.success('Решение сохранено и выгружено в CSV')
    } catch (e) {
      setError(await errorText(e))
    }
  }

  return (
    <Space direction="vertical" size={16} style={{ width: '100%' }}>
      <Card variant="borderless">
        <Input.TextArea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          maxLength={2000}
          showCount
          autoSize={{ minRows: 3, maxRows: 8 }}
          placeholder="Опишите нужную позицию, например: труба бесшовная 219х8 К52"
          onPressEnter={(e) => (e.ctrlKey || e.metaKey) && search()}
        />
        <Flex gap={8} wrap align="center" style={{ marginTop: 12 }}>
          <Button type="primary" size="large" loading={loading} onClick={() => search()}>
            Найти замены
          </Button>
          <Typography.Text type="secondary">Примеры:</Typography.Text>
          {EXAMPLES.map((text) => (
            <Tag
              key={text}
              style={{ cursor: 'pointer', marginInlineEnd: 0 }}
              onClick={() => {
                setQuery(text)
                search(text)
              }}
            >
              {text}
            </Tag>
          ))}
        </Flex>
      </Card>

      {error && <Alert type="error" showIcon message={error} />}

      {result && (
        <>
          <ul className="spec-legend">
            <li>«Не определено» — значение не указано в одном из текстов.</li>
            <li>«Не указано в обоих» — расхождения нет.</li>
            <li>Различие параметров не запрещает историческую замену — решает менеджер.</li>
          </ul>
          {missingMatches(result).length > 0 && (
            <Alert
              type="info"
              showIcon
              message={`В справочнике нет позиций ${missingMatches(result).join(' и ')} — точного совпадения нет.`}
              description="Показаны ближайшие кандидаты: совпадение марки исторически важнее совпадения размера (в 95% неточных замен марку сохраняли, размер отходил)."
            />
          )}
          {result.message && <Empty description={result.message} />}
          <Radio.Group value={pick} onChange={(e) => setPick(e.target.value)} style={{ width: '100%' }}>
            <Space direction="vertical" size={12} style={{ width: '100%' }}>
              {result.candidates.map((c, i) => (
                <Candidate key={c.id} c={c} index={i} selected={pick === c.id} />
              ))}
              <Card size="small" className={`cand ${pick === NONE ? 'selected' : ''}`}>
                <Radio value={NONE}>Нет подходящего кандидата</Radio>
              </Card>
            </Space>
          </Radio.Group>
          <Flex justify="end">
            <Button type="primary" size="large" disabled={!pick} onClick={exportCsv}>
              Сохранить решение и скачать CSV
            </Button>
          </Flex>
        </>
      )}
    </Space>
  )
}

export default function SearchApp() {
  return (
    <Shell
      title="Поиск номенклатуры"
      subtitle="До пяти ранее предложенных замен по описанию потребности. Решение о допустимости замены принимает менеджер."
    >
      <Search />
    </Shell>
  )
}
