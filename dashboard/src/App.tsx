import { useEffect, useRef, useState } from "react";

interface Metrics {
  total_predictions: number;
  p50_latency_ms: number;
  p99_latency_ms: number;
  throughput_recent: number;
  flagged_recent: number;
  score_histogram: { edges: number[]; counts: number[] };
  predictions_by_version: Record<string, number>;
  active_version: number | null;
}
interface Drift {
  feature: string;
  statistic: number;
  flagged: boolean;
  window_end: number;
  ts: string;
}
interface Model {
  version: number;
  auc: number;
  n_train: number;
  reason: string;
  is_active: boolean;
  trained_at: string;
}

function useLive<T>(url: string, ms: number): T | null {
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    let alive = true;
    const tick = () =>
      fetch(url)
        .then((r) => r.json())
        .then((d) => alive && setData(d))
        .catch(() => {});
    tick();
    const id = setInterval(tick, ms);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [url, ms]);
  return data;
}

export function App() {
  const metrics = useLive<Metrics>("/metrics", 1000);
  const drift = useLive<Drift[]>("/drift", 1500);
  const models = useLive<Model[]>("/models", 1500);
  const [busy, setBusy] = useState(false);
  const lastVersion = useRef<number | null>(null);

  useEffect(() => {
    if (metrics?.active_version != null) lastVersion.current = metrics.active_version;
  }, [metrics?.active_version]);

  const retrain = async () => {
    setBusy(true);
    await fetch("/retrain", { method: "POST" }).catch(() => {});
    setBusy(false);
  };

  const maxHist = Math.max(1, ...(metrics?.score_histogram.counts ?? [1]));
  const activeDrift = (drift ?? []).filter((d) => d.flagged);

  return (
    <div className="wrap">
      <h1><span className="live" />Real-Time Fraud Detection — Live Observability</h1>
      <div className="sub">
        Streaming scoring · drift monitoring · automated retrain loop. Updates every second, no refresh.
      </div>

      <div className="actions">
        <button onClick={retrain} disabled={busy}>{busy ? "retraining…" : "Trigger retrain"}</button>
      </div>

      <div className="grid">
        <div className="stat">
          <div className="l">Total scored</div>
          <div className="v">{metrics?.total_predictions.toLocaleString() ?? "—"}</div>
        </div>
        <div className="stat">
          <div className="l">p50 / p99 latency</div>
          <div className={`v ${(metrics?.p99_latency_ms ?? 99) < 50 ? "good" : "warn"}`}>
            {metrics ? `${metrics.p50_latency_ms}/${metrics.p99_latency_ms}` : "—"}<span style={{ fontSize: 13 }}> ms</span>
          </div>
        </div>
        <div className="stat">
          <div className="l">Flagged (recent)</div>
          <div className="v warn">{metrics?.flagged_recent ?? "—"}</div>
        </div>
        <div className="stat">
          <div className="l">Active model</div>
          <div className="v good">v{metrics?.active_version ?? "—"}</div>
        </div>
      </div>

      <div className="panels">
        <div className="panel">
          <h2>Fraud-score distribution (recent)</h2>
          {metrics?.score_histogram.counts.map((c, i) => (
            <div className="bar-row" key={i}>
              <span className="lab">
                {metrics.score_histogram.edges[i]?.toFixed(1)}–{metrics.score_histogram.edges[i + 1]?.toFixed(1)}
              </span>
              <span className="bar-track">
                <span className="bar-fill" style={{ width: `${(c / maxHist) * 100}%` }} />
              </span>
              <span style={{ width: 40 }}>{c}</span>
            </div>
          ))}
        </div>

        <div className="panel">
          <h2>Drift monitor {activeDrift.length > 0 && <span className="pill flag">{activeDrift.length} ALERTS</span>}</h2>
          <table>
            <thead><tr><th>Feature</th><th>PSI</th><th>Status</th><th>@n</th></tr></thead>
            <tbody>
              {(drift ?? []).slice(0, 8).map((d, i) => (
                <tr key={i}>
                  <td>{d.feature}</td>
                  <td>{d.statistic.toFixed(3)}</td>
                  <td><span className={`pill ${d.flagged ? "flag" : "ok"}`}>{d.flagged ? "DRIFT" : "stable"}</span></td>
                  <td>{d.window_end}</td>
                </tr>
              ))}
              {(drift ?? []).length === 0 && <tr><td colSpan={4} style={{ color: "#7a8699" }}>no drift checks yet — stream traffic to fill a window</td></tr>}
            </tbody>
          </table>
        </div>

        <div className="panel" style={{ gridColumn: "1 / -1" }}>
          <h2>Model-version timeline</h2>
          <table>
            <thead><tr><th>Version</th><th>AUC</th><th>Train n</th><th>Reason</th><th>Trained</th><th></th></tr></thead>
            <tbody>
              {(models ?? []).map((m) => (
                <tr key={m.version}>
                  <td>v{m.version}</td>
                  <td>{m.auc.toFixed(4)}</td>
                  <td>{m.n_train.toLocaleString()}</td>
                  <td>{m.reason}</td>
                  <td>{m.trained_at ? new Date(m.trained_at).toLocaleTimeString() : "—"}</td>
                  <td>{m.is_active && <span className="pill active">ACTIVE</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
