import { createRoot } from 'react-dom/client'

// The application is chosen at build time (VITE_APP), so each image ships only its own UI.
const name = import.meta.env.VITE_APP
let load
if (name === 'search') load = () => import('./apps/search/SearchApp.jsx')
else if (name === 'forecast') load = () => import('./apps/forecast/ForecastApp.jsx')
else if (name === 'ocr') load = () => import('./apps/ocr/OcrApp.jsx')

const root = createRoot(document.getElementById('root'))
if (load) {
  load().then(({ default: App }) => root.render(<App />))
} else {
  root.render(<p style={{ padding: 24 }}>Не задано приложение: переменная VITE_APP (search | forecast | ocr)</p>)
}
