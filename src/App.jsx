import { useEffect, useRef, useState } from "react";
import { classifyImage, isDemoMode, loadModel, NotMriError, onModelProgress } from "./api.js";
import "./App.css";

// Test accuracy of the DEPLOYED checkpoint (printed by the Kaggle export cell)
const MODEL_ACCURACY = "95.06%";
const N_TEST_IMAGES = "1,600";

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

function progressText(p) {
  if (!p) return "Analyzing the image…";
  if (p.stage === "downloading") {
    const amount = p.totalMB
      ? `${p.receivedMB.toFixed(0)} of ${p.totalMB.toFixed(0)} MB`
      : `${p.receivedMB.toFixed(0)} MB`;
    return `Downloading the model (first visit only): ${amount}`;
  }
  if (p.stage === "initialising") return "Preparing the model in your browser…";
  return "Analyzing the image…";
}

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | loading | done | error
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [modelProgress, setModelProgress] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => onModelProgress(setModelProgress), []);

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
    loadModel().catch(() => {}); // start downloading the model early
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
    try {
      const r = await classifyImage(file);
      setResult(r);
      setStatus("done");
    } catch (err) {
      if (err instanceof NotMriError) {
        setError(
          "This does not look like a brain MRI. MRI slices are grayscale, but this image is in colour. " +
            "Please upload a grayscale brain MRI slice (JPG or PNG)."
        );
        setStatus("idle");
        return;
      }
      console.error(err);
      setError("Could not load or run the model. Check your internet connection and try again.");
      setStatus("error");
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
  const downloading = modelProgress?.stage === "downloading";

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
            highlights the regions that influenced its decision, right in your browser.
          </p>
          <div className="chips">
            <span className="chip">ResNet50</span>
            <span className="chip">4 classes</span>
            <span className="chip">Grad-CAM</span>
            <span className="chip">{MODEL_ACCURACY} test accuracy</span>
            <span className="chip">Runs in your browser</span>
          </div>
        </div>
      </header>

      {/* ---------- DISCLAIMER ---------- */}
      <div className="disclaimer" role="note">
        <strong>Research demonstration only.</strong> This tool is not a medical device and must not
        be used for diagnosis or treatment decisions. Your image never leaves your device: the model
        runs inside your browser.
      </div>

      {isDemoMode && (
        <div className="demo-banner">
          Demo mode: no model connected yet, so results are examples. Set <code>VITE_MODEL_URL</code> to
          the address of your ONNX model file.
        </div>
      )}

      <main className="container">
        <section className="grid">
          {/* ---------- UPLOAD CARD ---------- */}
          <div className="card">
            <h2>
              <StepBadge n={1} /> Upload MRI image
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
                <p>{progressText(modelProgress)}</p>
                {downloading && modelProgress.percent !== null && (
                  <div className="progress">
                    <div className="progress-fill" style={{ width: `${modelProgress.percent}%` }} />
                  </div>
                )}
                {downloading && (
                  <p className="hint">The model is saved in your browser, so later visits start instantly.</p>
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
                        <img src={result.heatmapUrl} alt="Grad-CAM explanation map" />
                      ) : (
                        <div className="cam-placeholder">Heatmap appears when the model is connected</div>
                      )}
                      <figcaption>Grad-CAM</figcaption>
                    </figure>
                  </div>
                  <p className="cam-note">
                    Warmer colours mark the regions that most influenced the prediction. Grad-CAM shows
                    what the model used; it is not a tumor outline. Results are only meaningful for
                    brain MRI slices.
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
              <li>The model is downloaded once and runs in your browser.</li>
              <li>Your image is resized to 224 × 224 and normalised.</li>
              <li>A ResNet50 network scores four classes.</li>
              <li>Grad-CAM shows which regions drove the score.</li>
            </ol>
          </div>
          <div className="info-card">
            <h3>Model performance</h3>
            <p className="big-stat">{MODEL_ACCURACY}</p>
            <p>
              Test accuracy on {N_TEST_IMAGES} held-out images. Accuracy on scans from other
              hospitals or scanners may be lower.
            </p>
            <p className="limit-note">
              The model only knows brain MRI slices. Any other image is still forced into one of the
              four classes, so its result is meaningless.
            </p>
          </div>
          <div className="info-card">
            <h3>Privacy</h3>
            <p>
              Your image is never uploaded: all processing happens on your own device. Please still
              use anonymised images only.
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
          al., 2015), SARTAJ and Br35H. Integrated Gradients, GradientSHAP and Occlusion analyses are
          reported in the accompanying research.
        </p>
      </footer>
    </div>
  );
}
