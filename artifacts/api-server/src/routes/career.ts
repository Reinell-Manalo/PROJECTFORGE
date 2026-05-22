import { Router } from "express";

const router = Router();

const FLASK_URL = process.env.FLASK_URL ?? "http://localhost:8000";

async function proxyToFlask(path: string, body: unknown) {
  const response = await fetch(`${FLASK_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(`Flask responded with ${response.status}`);
  }
  return response.json();
}

router.post("/chat", async (req, res) => {
  try {
    const data = await proxyToFlask("/chat", req.body);
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: "Career AI service unavailable. Please try again shortly." });
  }
});

router.post("/predict", async (req, res) => {
  try {
    const data = await proxyToFlask("/predict", req.body);
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: "Career AI service unavailable. Please try again shortly." });
  }
});

export default router;
