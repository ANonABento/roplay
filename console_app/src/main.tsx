import { createRoot } from 'react-dom/client'
import './styles.css'
import './link'     // the safety link starts at once, before anything draws
import './feed'
import { App } from './App'

createRoot(document.getElementById('root')!).render(<App />)
