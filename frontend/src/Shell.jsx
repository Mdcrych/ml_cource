import { useEffect } from 'react'
import { App as AntApp, ConfigProvider, Layout, Typography, theme } from 'antd'
import ruRU from 'antd/locale/ru_RU'
import dayjs from 'dayjs'
import 'dayjs/locale/ru'
import './styles.css'

dayjs.locale('ru')

// Light theme only: the UI never follows the OS dark mode.
const themeConfig = {
  algorithm: theme.defaultAlgorithm,
  token: {
    colorPrimary: '#285f8f',
    colorInfo: '#285f8f',
    colorSuccess: '#16a34a',
    colorWarning: '#d97706',
    colorError: '#dc2626',
    colorBgLayout: '#f7f7f7',
    colorBgContainer: '#ffffff',
    colorText: '#202124',
    colorTextSecondary: '#5f6368',
    colorBorderSecondary: '#dddddd',
    borderRadius: 4,
    borderRadiusLG: 6,
    fontFamily: 'Arial, "Segoe UI", sans-serif',
    fontSize: 15,
  },
  components: {
    Card: { boxShadowTertiary: 'none' },
    Button: { controlHeight: 36, fontWeight: 400 },
    Input: { controlHeight: 36 },
    Select: { controlHeight: 36 },
  },
}

export default function Shell({ title, subtitle, children }) {
  useEffect(() => {
    document.title = title
  }, [title])
  return (
    <ConfigProvider locale={ruRU} theme={themeConfig}>
      <AntApp>
        <Layout className="page">
          <header className="topbar">
            <div className="topbar-inner">
              <div>
                <Typography.Title level={4} style={{ margin: 0, lineHeight: 1.2 }}>
                  {title}
                </Typography.Title>
                <Typography.Text type="secondary" className="subtitle">
                  {subtitle}
                </Typography.Text>
              </div>
            </div>
          </header>
          <Layout.Content className="content">{children}</Layout.Content>
        </Layout>
      </AntApp>
    </ConfigProvider>
  )
}
