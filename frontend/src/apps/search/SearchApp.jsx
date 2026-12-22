import { Fragment, useEffect, useState } from 'react'
import { App, Button, Input, Radio } from 'antd'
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

/** True when no candidate matches every size and grade given in the query at once. */
function noExact(result) {
  if (!result?.candidates?.length) return false
  const given = ['diameter', 'wall', 'steel'].filter((f) => result.query_specs?.[f] && result.query_specs[f] !== UNKNOWN)
  if (!given.length) return false
  return !result.candidates.some((c) => given.every((f) => c.comparison?.find((r) => r.field === f)?.status === 'match'))
}

/** Status of one characteristic as the user should read it. */
function statusOf(row) {
  const q = row.query === UNKNOWN
  const c = row.candidate === UNKNOWN
  if (q && c) return { kind: 'none', note: 'не указано ни там, ни там' }
  if (q) return { kind: 'unknown', note: 'в запросе не указано' }
  if (c) return { kind: 'unknown', note: `в запросе ${row.query}, проверьте` }
  if (row.status === 'match') return { kind: 'match', note: 'совпадает' }
  return { kind: 'differ', note: `в запросе ${row.query}` }
}

function Specs({ rows }) {
  return (
    <div className="specs">
      {rows.map((row) => {
        const s = statusOf(row)
        return (
          <div key={row.field} className={`spec ${s.kind}`}>
            <div className="spec-label">{row.label}</div>
            <div className="spec-value">{row.candidate === UNKNOWN ? '—' : row.candidate}</div>
            <div className="spec-note">{s.note}</div>
          </div>
        )
      })}
    </div>
  )
}

function Candidate({ c, selected, onPick }) {
  return (
    <div className={`cand ${selected ? 'selected' : ''}`} onClick={onPick}>
      <Radio value={c.id} aria-label={`Выбрать: ${c.name}`} />
      <div>
        <div className="cand-top">
          <div className="cand-name">{c.name}</div>
          <div className="cand-score" title="Согласие источников поиска от 0 до 100. Это не вероятность совместимости.">
            <b>{Math.round(c.score)}</b>
            сходство
          </div>
        </div>
        <Specs rows={c.comparison} />
        <div className="cand-src">
          {c.id}. Источник: {c.sources.slice(0, 2).map((s) => `${s.file}, лист «${s.sheet}», строка ${s.row}`).join('; ')}
          {c.sources.length > 2 && ` и ещё ${c.sources.length - 2}`}
        </div>
      </div>
    </div>
  )
}

/** Characteristics the service extracted from the query: a wrong one is visible before the choice. */
function Understood({ rows }) {
  return (
    <div className="panel">
      <h2 style={{ marginBottom: 10 }}>Что найдено в запросе</h2>
      <dl className="understood">
        {rows.map((row) => (
          <Fragment key={row.field}>
            <dt>{row.label}</dt>
            <dd className={row.query === UNKNOWN ? 'empty' : ''}>{row.query === UNKNOWN ? 'не указано' : row.query}</dd>
          </Fragment>
        ))}
      </dl>
    </div>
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

  const found = result?.candidates?.length > 0
  const missing = missingMatches(result)
  return (
    <div className="search-grid">
      <div className="stack search-side">
        <div className="panel stack">
          <div className="field">
            <label htmlFor="query">Описание нужной позиции</label>
            <Input.TextArea
              id="query"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              maxLength={2000}
              autoSize={{ minRows: 4, maxRows: 10 }}
              placeholder="Например: труба бесшовная 219х8 К52"
              onPressEnter={(e) => (e.ctrlKey || e.metaKey) && search()}
            />
          </div>
          <Button type="primary" size="large" block loading={loading} onClick={() => search()}>
            Найти замены
          </Button>
          <div>
            <p className="muted" style={{ marginBottom: 6 }}>Примеры запросов</p>
            {EXAMPLES.map((text) => (
              <button
                type="button"
                key={text}
                className="example"
                onClick={() => {
                  setQuery(text)
                  search(text)
                }}
              >
                {text}
              </button>
            ))}
          </div>
        </div>
        {found && <Understood rows={result.candidates[0].comparison} />}
      </div>

      <div className="stack">
        {error && <div className="notice error" role="alert">{error}</div>}
        {!result && !error && (
          <div className="panel">
            <h2>Как подобрать замену</h2>
            <ol className="steps">
              <li>Введите описание из заявки клиента. Лучше всего помогают размер и марка стали.</li>
              <li>Сравните до пяти позиций, которые предлагались раньше. Расхождения выделены цветом.</li>
              <li>Отметьте подходящую позицию или вариант «Нет подходящей» и скачайте решение в CSV.</li>
            </ol>
          </div>
        )}
        {result && (
          <>
            {(missing.length > 0 || noExact(result)) && (
              <div className="notice warn">
                <b>Точного совпадения нет.</b>{' '}
                {missing.length > 0
                  ? `Среди найденных позиций нет ни одной ${missing.join(' и ')}.`
                  : 'Ни у одной позиции не совпали сразу диаметр, стенка и марка.'}{' '}
                Показаны ближайшие.
              </div>
            )}
            {result.message && <div className="notice">{result.message}</div>}
            <Radio.Group value={pick} onChange={(e) => setPick(e.target.value)} style={{ width: '100%' }}>
              <div className="stack" style={{ gap: 12 }}>
                {result.candidates.map((c) => (
                  <Candidate key={c.id} c={c} selected={pick === c.id} onPick={() => setPick(c.id)} />
                ))}
                <div className={`cand ${pick === NONE ? 'selected' : ''}`} onClick={() => setPick(NONE)}>
                  <Radio value={NONE} aria-label="Нет подходящей позиции" />
                  <div className="cand-name">Нет подходящей позиции</div>
                </div>
              </div>
            </Radio.Group>
            <div className="decision">
              <span className="muted">
                {pick ? 'Выбор сделан. Сохраните решение.' : 'Отметьте позицию, чтобы сохранить решение.'}
              </span>
              <Button type="primary" disabled={!pick} onClick={exportCsv}>
                Сохранить и скачать CSV
              </Button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

export default function SearchApp() {
  return (
    <Shell
      title="Подбор замены по номенклатуре"
      subtitle="Сервис находит до пяти позиций, которые раньше предлагались на похожие запросы. Решение о допустимости замены принимает менеджер."
    >
      <Search />
    </Shell>
  )
}
