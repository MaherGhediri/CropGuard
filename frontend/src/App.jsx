import React, { useEffect, useState } from "react";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];

function formatClassName(raw) {
  if (!raw) return "";
  return raw.replace(/___/g, " — ").replace(/_/g, " ");
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [apiError, setApiError] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    let active = true;
    async function checkHealth() {
      try {
        const res = await fetch(`${API_BASE}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (active) {
          setHealth(data);
          setApiError("");
        }
      } catch {
        if (active) {
          setHealth(null);
          setApiError(`Cannot reach CropGuard API at ${API_BASE}. Make sure the backend is running.`);
        }
      }
    }
    checkHealth();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFileSelect(file) {
    setError("");
    setResult(null);
    if (!file) return;

    if (!ALLOWED_TYPES.includes(file.type)) {
      setError("Unsupported file type. Please upload a JPEG, PNG, or WebP leaf image.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setError("File is too large (max 10 MB).");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  }

  async function handleAnalyze() {
    if (!selectedFile) return;
    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const endpoint = health?.gradcam_loaded ? "/predict/visualize" : "/predict";
      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        body: formData,
      });

      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status === 503) {
          throw new Error(payload.detail || "Model is not loaded yet on the server (503).");
        }
        throw new Error(payload.detail || `Request failed with status ${res.status}`);
      }
      setResult(payload);
    } catch (err) {
      if (err instanceof TypeError) {
        setError(`Cannot reach CropGuard API at ${API_BASE}. Check that the backend server is running.`);
      } else {
        setError(err.message || "Prediction failed.");
      }
    } finally {
      setLoading(false);
    }
  }

  const sortedProbs = result?.probabilities
    ? [...result.probabilities].sort((a, b) => b.probability - a.probability)
    : [];

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>CropGuard</h1>
          <p className="subtitle">Explainable Tomato Leaf Disease Classifier (ONNX + Grad-CAM)</p>
        </div>
        <div className={`status-pill ${health?.model_loaded ? "ok" : "warn"}`}>
          {health
            ? health.model_loaded
              ? `API Online · ${health.model_version || "model loaded"}`
              : "API Online · Model not loaded"
            : "API Offline"}
        </div>
      </header>

      {apiError && <div className="banner error">{apiError}</div>}

      <main className="grid">
        <section className="card">
          <h2>1. Upload Leaf Image</h2>
          <div
            className={`dropzone ${isDragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleFileSelect(e.dataTransfer.files?.[0]);
            }}
          >
            <input
              id="file-input"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => handleFileSelect(e.target.files?.[0])}
            />
            <label htmlFor="file-input" className="dropzone-label">
              {previewUrl ? (
                <img src={previewUrl} alt="Selected leaf preview" className="preview-img" />
              ) : (
                <span>Drag &amp; drop a tomato leaf image here, or click to browse (JPEG/PNG/WebP)</span>
              )}
            </label>
          </div>

          <div className="actions">
            <button
              type="button"
              className="btn-primary"
              disabled={!selectedFile || loading}
              onClick={handleAnalyze}
            >
              {loading ? "Analyzing..." : "Analyze Leaf"}
            </button>
            {selectedFile && (
              <span className="file-meta">
                {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
              </span>
            )}
          </div>

          {error && <div className="banner error">{error}</div>}
        </section>

        <section className="card">
          <h2>2. Prediction &amp; Explanation</h2>
          {!result && !loading && (
            <p className="placeholder">Upload an image and click &ldquo;Analyze Leaf&rdquo; to see results.</p>
          )}
          {loading && <p className="placeholder">Running ONNX inference and Grad-CAM...</p>}

          {result && (
            <div className="results">
              <div className="prediction-header">
                <div>
                  <span className="label">Predicted Class</span>
                  <div className="pred-class">{formatClassName(result.predicted_class)}</div>
                </div>
                <div className="confidence-box">
                  <span className="label">Confidence</span>
                  <div className="confidence-val">{(result.confidence * 100).toFixed(1)}%</div>
                </div>
              </div>

              <div className="meta-row">
                <span>Model: {result.model_version}</span>
                <span>Latency: {result.latency_ms.toFixed(1)} ms</span>
              </div>

              <h3>Class Probabilities</h3>
              <div className="prob-list">
                {sortedProbs.map((item) => (
                  <div key={item.class_name} className="prob-item">
                    <div className="prob-label">
                      <span>{formatClassName(item.class_name)}</span>
                      <span>{(item.probability * 100).toFixed(1)}%</span>
                    </div>
                    <div className="prob-bar-bg">
                      <div
                        className="prob-bar-fill"
                        style={{ width: `${Math.max(item.probability * 100, 1)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {result.gradcam_image_base64 && (
                <div className="gradcam-box">
                  <h3>Grad-CAM Attention Overlay</h3>
                  <img
                    src={
                      result.gradcam_image_base64.startsWith("data:")
                        ? result.gradcam_image_base64
                        : `data:image/png;base64,${result.gradcam_image_base64}`
                    }
                    alt="Grad-CAM heatmap overlay"
                    className="gradcam-img"
                  />
                  <p className="explanation">{result.gradcam_explanation}</p>
                </div>
              )}

              <p className="disclaimer">{result.disclaimer}</p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
