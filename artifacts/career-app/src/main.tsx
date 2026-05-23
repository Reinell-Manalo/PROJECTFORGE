import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";

// Apply saved theme before React mounts to prevent flash of wrong mode
const savedTheme = localStorage.getItem("forge-theme") ?? "light";
document.documentElement.classList.toggle("dark", savedTheme === "dark");

createRoot(document.getElementById("root")!).render(<App />);
