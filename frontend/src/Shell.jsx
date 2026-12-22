import { useEffect, useState } from 'react'
import { App as AntApp, ConfigProvider, theme } from 'antd'
import ruRU from 'antd/locale/ru_RU'
import dayjs from 'dayjs'
import 'dayjs/locale/ru'
import '@fontsource/golos-text/400.css'
import '@fontsource/golos-text/500.css'
import '@fontsource/golos-text/600.css'
import '@fontsource/jetbrains-mono/500.css'
import './styles.css'
import { api, errorText } from './api.js'

dayjs.locale('ru')

// Light theme only: the UI never follows the OS dark mode. Keep in sync with :root in styles.css.
const themeConfig = {
  algorithm: theme.defaultAlgorithm,
  token: {
    colorPrimary: '#0e6655',
    colorInfo: '#0e6655',
    colorLink: '#0e6655',
    colorSuccess: '#1f7a45',
    colorWarning: '#a15c07',
    colorError: '#b3261e',
    colorBgLayout: '#f3f4f1',
    colorBgContainer: '#ffffff',
    colorText: '#1b2321',
    colorTextSecondary: '#5b6561',
    colorTextDescription: '#5b6561',
    colorTextPlaceholder: '#7b847f',
    colorBorder: '#c9cec7',
    colorBorderSecondary: '#dde0da',
    borderRadius: 6,
    borderRadiusLG: 8,
    fontFamily: '"Golos Text", "Segoe UI", sans-serif',
    fontSize: 15,
    controlHeight: 38,
    controlHeightLG: 44,
  },
  components: {
    Button: { fontWeight: 500, primaryShadow: 'none', defaultShadow: 'none', dangerShadow: 'none' },
  },
}

/** Whether the API behind the page is ready; the reason is shown before the user starts working. */
function useHealth() {
  const [health, setHealth] = useState({ state: 'loading' })
  useEffect(() => {
    let timer
    let active = true
    const ask = async () => {
      try {
        const { data } = await api.get('/health', { timeout: 10000 })
        if (active) setHealth({ state: 'ok', version: data.version })
      } catch (e) {
        const text = await errorText(e)
        if (!active) return
        setHealth({ state: 'error', text })
        timer = setTimeout(ask, 5000) // the API may still be loading its models
      }
    }
    ask()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [])
  return health
}

const STATE = { loading: 'Проверка сервиса', ok: 'Сервис готов', error: 'Сервис не готов' }

export default function Shell({ title, subtitle, children }) {
  const health = useHealth()
  useEffect(() => {
    document.title = title
  }, [title])
  return (
    <ConfigProvider locale={ruRU} theme={themeConfig}>
      <AntApp>
        <header className="topbar">
          <div className="topbar-inner">
            <h1>{title}</h1>
            <span className={`health ${health.state}`} role="status">
              {STATE[health.state]}
              {health.version && <span className="health-version">версия {health.version}</span>}
            </span>
          </div>
        </header>
        <main className="content">
          <p className="lead">{subtitle}</p>
          {health.state === 'error' && (
            <div className="notice error" role="alert">
              <b>Сервис пока не отвечает.</b> {health.text}. Страница повторяет проверку каждые 5 секунд.
            </div>
          )}
          {children}
        </main>
      </AntApp>
    </ConfigProvider>
  )
}
