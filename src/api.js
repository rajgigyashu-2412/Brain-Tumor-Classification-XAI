import { Client, handle_file } from "@gradio/client";

// Your Hugging Face Space, e.g. "your-username/brain-tumor-classifier".
// Set it in a .env file locally and in Vercel: Settings -> Environment Variables.
const SPACE = import.meta.env.VITE_HF_SPACE;

// Without a Space configured, the site runs in demo mode with fake results,
// so you can design and test the page before the backend is ready.
export const isDemoMode = !SPACE;

let clientPromise = null;

function getClient() {
  if (!clientPromise) {
    clientPromise = Client.connect(SPACE).catch((err) => {
      clientPromise = null; // allow a retry if the Space was asleep
      throw err;
    });
  }
  return clientPromise;
}

export async function classifyImage(file) {
  if (isDemoMode) return mockResult();
  const client = await getClient();
  const result = await client.predict("/classify", { image: handle_file(file) });
  return parseResult(result.data);
}

// Gradio returns [labelOutput, heatmapImage]
function parseResult(data) {
  const [label, cam] = data;

  let confidences = [];
  if (label && Array.isArray(label.confidences)) {
    confidences = label.confidences.map((c) => ({ label: c.label, confidence: c.confidence }));
  } else if (label && typeof label === "object") {
    confidences = Object.entries(label)
      .filter(([, v]) => typeof v === "number")
      .map(([k, v]) => ({ label: k, confidence: v }));
  }
  confidences.sort((a, b) => b.confidence - a.confidence);

  const heatmapUrl = typeof cam === "string" ? cam : cam?.url ?? null;

  return { top: confidences[0], confidences, heatmapUrl, demo: false };
}

function mockResult() {
  return new Promise((resolve) =>
    setTimeout(
      () =>
        resolve({
          top: { label: "Glioma", confidence: 0.87 },
          confidences: [
            { label: "Glioma", confidence: 0.87 },
            { label: "Meningioma", confidence: 0.08 },
            { label: "Pituitary", confidence: 0.03 },
            { label: "No tumor", confidence: 0.02 },
          ],
          heatmapUrl: null,
          demo: true,
        }),
      1500
    )
  );
}
