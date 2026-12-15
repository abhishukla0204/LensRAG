import { ArrowRight } from "lucide-react";
import type { TraceStep } from "../types";

interface TraceBarProps {
  trace: TraceStep[];
}

export function TraceBar({ trace }: TraceBarProps) {
  if (!trace.length) return null;

  return (
    <div className="trace-bar" aria-label="LangGraph execution trace">
      {trace.map((step, idx) => (
        <span key={`${step.node}-${idx}`} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <span
            className={`trace-step ${step.status}`}
            title={`${step.node} (${step.duration_ms}ms): ${step.detail}`}
          >
            <span>{step.node}</span>
            <span style={{ opacity: 0.7 }}>{step.duration_ms}ms</span>
          </span>
          {idx < trace.length - 1 && <ArrowRight size={11} className="trace-arrow" />}
        </span>
      ))}
    </div>
  );
}
