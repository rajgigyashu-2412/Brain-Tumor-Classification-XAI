import { useEffect, useRef, useState } from "react";
import { classifyImage, isDemoMode } from "./api.js";
import "./App.css";

const CLASS_INFO = {
  Glioma: {
    color: "#D93025",
    text: "A tumor arising from glial cells inside the brain tissue.",
  },
  Meningioma: {
    color: "#E07B00",
    text: "A tumor arising from the meninges, the membranes covering the brain.",
  },
  Pituitary: {
    color: "#7B3FE4",
    text: "A tumor of the pituitary gland at the base of the brain.",
  },
  "No tumor": {
    color: "#1F7A4D",
    text: "The model did not detect a tumor pattern in this image.",
  },
};

const ACCEPTED_TYPES = ["image/jpeg", "image/png"];
const MAX_MB = 10;
const LOW_CONFIDENCE = 0.6;

const infoFor = (label) => CLASS_INFO[label] ?? { color: "#2E6FD8", text: "" };
const pct = (x) => `${(x * 100).toFixed(1)}%`;

function BrainIcon({ size = 36 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="14" fill="rgba(255,255,255,0.12)" />
      <path d="M32 14c-4-4-12-3-14 3-5 1-7 7-4 11-3 4-1 10 4 11 1 6 9 9 14 4V14z" fill="#9FC0F5" />
      <path d="M32 14c4-4 12-3 14 3 5 1 7 7 4 11 3 4 1 10-4 11-1 6-9 9-14 4V14z" fill="#DCE6F7" />
      <path d="M32 14v29" stroke="#1E2761" strokeWidth="2" />
    </svg>
  );
}

function UploadIcon() {
  return (
    <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 16V4" />
      <path d="m7 9 5-5 5 5" />
      <path d="M20 16v2a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-2" />
    </svg>
  );
}

function StepBadge({ n }) {
  return <span className="step-badge">{n}</span>;
}

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | loading | done | error
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [slow, setSlow] = useState(false);
  const inputRef = useRef(null);

  // Free the browser memory used by the old preview image
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  function selectFile(f) {
    if (!f) return;
    if (!ACCEPTED_TYPES.includes(f.type)) {
      setError("Please choose a JPG or PNG image.");
      return;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`This image is larger than ${MAX_MB} MB.`);
      return;
    }
    setError("");
    setResult(null);
    setStatus("idle");
    setFile(f);
    setPreview(URL.createObjectURL(f));
  }

  function onDrop(e) {
    e.preventDefault();
    setDragOver(false);
    selectFile(e.dataTransfer.files?.[0]);
  }

  async function analyze() {
    if (!file) return;
    setStatus("loading");
    setError("");
    setResult(null);
    setSlow(false);
    const timer = setTimeout(() => setSlow(true), 8000);
    try {
      const r = await classifyImage(file);
      setResult(r);
      setStatus("done");
    } catch (err) {
      console.error(err);
      setError("Analysis failed. The model may still be starting up, so please try again in a minute.");
      setStatus("error");
    } finally {
      clearTimeout(timer);
    }
  }

  function reset() {
    setFile(null);
    setPreview(null);
    setResult(null);
    setStatus("idle");
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  const top = result?.top;
  const topInfo = top ? infoFor(top.label) : null;

  return (
    <div className="app">
      {/* ---------- HERO ---------- */}
      <header className="hero">
        <div className="hero-inner">
          <div className="brand">
            <BrainIcon />
            <span>Brain Tumor MRI Classifier</span>
          </div>
          <h1>
            Tumor-type classification <span className="hero-accent">with visual explanations</span>
          </h1>
          <p className="hero-sub">
            Upload a brain MRI slice. A ResNet50 deep-learning model estimates the tumor type and
            highlights the regions that influenced its decision.
          </p>
          <div className="chips">
            <span className="chip">ResNet50</span>
            <span className="chip">4 classes</span>
            <span className="chip">Grad-CAM</span>
            <span className="chip">95.81% test accuracy</span>
          </div>
        </div>
      </header>

      {/* ---------- DISCLAIMER ---------- */}
      <div className="disclaimer" role="note">
        <strong>Research demonstration only.</strong> This tool is not a medical device and must not
        be used for diagnosis or treatment decisions. Upload only anonymised images; images are
        processed in memory and not stored.
      </div>

      {isDemoMode && (
        <div className="demo-banner">
          Demo mode: no model connected yet, so results are examples. Set <code>VITE_HF_SPACE</code> to
          connect your Hugging Face Space.
        </div>
      )}

      <main className="container">
        <section className="grid">
          {/* ---------- UPLOAD CARD ---------- */}
          <div className="card">
            <h2>
              <StepBadge n={1} /> Tere maa ki pakoda
            </h2>

            {!preview ? (
              <label
                className={`dropzone ${dragOver ? "drag" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={onDrop}
              >
                <input
                  ref={inputRef}
                  type="file"
                  accept="image/png,image/jpeg"
                  onChange={(e) => selectFile(e.target.files?.[0])}
                  hidden
                />
                <span className="drop-icon">
                  <UploadIcon />
                </span>
                <span className="drop-title">Drag and drop an MRI image</span>
                <span className="drop-sub">or click to browse · JPG or PNG · up to {MAX_MB} MB</span>
              </label>
            ) : (
              <div className="preview">
                <img src={preview} alt="Uploaded MRI" />
                <div className="preview-bar">
                  <span className="file-name" title={file?.name}>
                    {file?.name}
                  </span>
                  <button className="btn-ghost" onClick={reset} disabled={status === "loading"}>
                    Change image
                  </button>
                </div>
              </div>
            )}

            {error && status !== "error" && <div className="error">{error}</div>}

            <button
              className="btn-primary"
              onClick={analyze}
              disabled={!file || status === "loading"}
            >
              {status === "loading" ? "Analyzing…" : "Analyze image"}
            </button>
          </div>

          {/* ---------- RESULTS CARD ---------- */}
          <div className="card">
            <h2>
              <StepBadge n={2} /> Results
            </h2>

            {status === "idle" && (
              <div className="placeholder">
                <BrainIcon size={56} />
                <p>Upload an MRI image and click <strong>Analyze image</strong> to see the prediction.</p>
              </div>
            )}

            {status === "loading" && (
              <div className="placeholder">
                <div className="spinner" />
                <p>Analyzing the image…</p>
                {slow && (
                  <p className="hint">
                    The model is waking up after being idle. The first run can take up to a minute.
                  </p>
                )}
              </div>
            )}

            {status === "error" && (
              <div className="placeholder">
                <div className="error">{error}</div>
                <button className="btn-ghost" onClick={analyze}>
                  Try again
                </button>
              </div>
            )}

            {status === "done" && top && (
              <div className="result">
                <div className="prediction" style={{ "--accent": topInfo.color }}>
                  <span className="pred-label">Predicted class</span>
                  <span className="pred-class">{top.label}</span>
                  <span className="pred-conf">{pct(top.confidence)} confidence</span>
                  <p className="pred-text">{topInfo.text}</p>
                  {top.confidence < LOW_CONFIDENCE && (
                    <div className="warn">
                      Low confidence: the model is uncertain about this image.
                    </div>
                  )}
                </div>

                <div className="bars">
                  <h3>Class probabilities</h3>
                  {result.confidences.map((c) => (
                    <div className="bar-row" key={c.label}>
                      <span className="bar-name">{c.label}</span>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${Math.max(c.confidence * 100, 1)}%`,
                            background: infoFor(c.label).color,
                          }}
                        />
                      </div>
                      <span className="bar-val">{pct(c.confidence)}</span>
                    </div>
                  ))}
                </div>

                <div className="cam">
                  <h3>Where the model looked</h3>
                  <div className="cam-pair">
                    <figure>
                      <img src={preview} alt="Input MRI" />
                      <figcaption>Input</figcaption>
                    </figure>
                    <figure>
                      {result.heatmapUrl ? (
                        <img src={result.heatmapUrl} alt="Grad-CAM heatmap" />
                      ) : (
                        <div className="cam-placeholder">Heatmap appears when the model is connected</div>
                      )}
                      <figcaption>Grad-CAM</figcaption>
                    </figure>
                  </div>
                  <p className="cam-note">
                    Warmer colours mark the regions that most influenced the prediction. Grad-CAM is a
                    coarse explanation, not a tumor outline.
                  </p>
                </div>

                {result.demo && <p className="demo-note">Example result (demo mode), not a real prediction.</p>}
              </div>
            )}
          </div>
        </section>

        {/* ---------- INFO CARDS ---------- */}
        <section className="info-grid">
          <div className="info-card">
            <h3>How it works</h3>
            <ol>
              <li>Your image is resized and normalised.</li>
              <li>A ResNet50 network scores four classes.</li>
              <li>Grad-CAM shows which regions drove the score.</li>
            </ol>
          </div>
          <div className="info-card">
            <h3>Model performance</h3>
            <p className="big-stat">95.81%</p>
            <p>
              Test accuracy on 1,600 held-out images. Accuracy on scans from other hospitals or
              scanners may be lower.
            </p>
          </div>
          <div className="info-card">
            <h3>Privacy</h3>
            <p>
              Images are sent only to the model for analysis and are not saved. Please remove any
              patient details before uploading.
            </p>
          </div>
        </section>
      </main>

      <footer className="footer">
        <p>
          Developed by Gigyashu Raj, Department of Biotechnology, NIT Andhra Pradesh · Guide: Dr. Nisha
          Amarnath Jonniya
        </p>
        <p className="footer-small">
          Trained on the Brain Tumor MRI Dataset (Nickparvar, Kaggle), compiled from Figshare (Cheng et
          al., 2015), SARTAJ and Br35H.
        </p>
      </footer>
    </div>
  );
}
