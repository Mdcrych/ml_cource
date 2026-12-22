import axios from 'axios'

// Same-origin: nginx proxies /v1 and /health to the service API.
export const api = axios.create({ baseURL: '', timeout: 10 * 60 * 1000 })

/** Human-readable message from a failed request (FastAPI puts it in `detail`). */
export async function errorText(error) {
  const data = error?.response?.data
  if (data instanceof Blob) {
    try {
      const parsed = JSON.parse(await data.text())
      if (parsed.detail) return String(parsed.detail)
    } catch {
      /* not JSON */
    }
  }
  if (data?.detail) {
    return typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
  }
  if (error?.response) return `Ошибка сервера (${error.response.status})`
  return `Нет связи с сервисом: ${error?.message ?? 'неизвестная ошибка'}`
}

/** Save a Blob as a file download. */
export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
