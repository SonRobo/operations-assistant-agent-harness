import { Fragment, type ReactNode } from "react";
import { SimpleMarkdown } from "./SimpleMarkdown";

interface StructuredDescriptionProps {
  text: string;
  compact?: boolean;
}

interface ParsedSection {
  heading: string | null;
  body: string;
}

const KNOWN_SECTION_LABELS = [
  "AFFECTED SERVICES?",
  "AFFECTED SERVICE",
  "SERVICE",
  "SUMMARY",
  "IMPACT",
  "CURRENT STATUS",
  "STATUS",
  "TELEMETRY EVIDENCE",
  "TELEMETRY",
  "METRICS",
  "EVIDENCE",
  "SUSPECTED CAUSE",
  "ROOT CAUSE FINDINGS",
  "ROOT CAUSE",
  "CAUSE",
  "FINDINGS",
  "OBSERVATIONS",
  "POLICY BASIS",
  "SEVERITY JUSTIFICATION",
  "SEVERITY BASIS",
  "ESCALATION BASIS",
  "RECOMMENDED MITIGATION",
  "MITIGATION STEPS",
  "MITIGATION",
  "REMEDIATION",
  "NEXT STEPS",
  "ACTION ITEMS",
  "TIMELINE",
  "BACKGROUND",
  "NOTES",
];

const KNOWN_LABELS_PATTERN = KNOWN_SECTION_LABELS.join("|");

// Matches either:
//  - Line-start label (case-insensitive, optional markdown bold), e.g. "IMPACT:", "**Impact:**", "Telemetry:"
//  - Inline ALL-CAPS label after sentence punctuation/separators, e.g. "...failing. TELEMETRY: ..."
const LINE_START_HEADING_RE = new RegExp(
  `(^|\\n)\\s*(?:\\*\\*)?(${KNOWN_LABELS_PATTERN})(?:\\s*\\([^\\n)]{1,48}\\))?(?:\\*\\*)?\\s*:\\s*(?:\\*\\*)?`,
  "gi",
);

const INLINE_CAPS_HEADING_RE = new RegExp(
  `([.!?;|—–-]\\s+)(?:\\*\\*)?(${KNOWN_LABELS_PATTERN})(?:\\s*\\([^\\n)]{1,48}\\))?(?:\\*\\*)?\\s*:\\s*(?:\\*\\*)?`,
  "g",
);

interface HeadingMatch {
  prefixLen: number;
  index: number;
  fullLen: number;
  heading: string;
}

function findOperationalHeadings(text: string): HeadingMatch[] {
  const byIndex = new Map<number, HeadingMatch>();

  for (const m of text.matchAll(LINE_START_HEADING_RE)) {
    const idx = m.index ?? 0;
    const prefixLen = m[1].length;
    byIndex.set(idx + prefixLen, {
      prefixLen,
      index: idx,
      fullLen: m[0].length,
      heading: formatHeadingLabel(m[2]),
    });
  }

  for (const m of text.matchAll(INLINE_CAPS_HEADING_RE)) {
    const idx = m.index ?? 0;
    const prefixLen = m[1].length;
    const key = idx + prefixLen;
    if (!byIndex.has(key)) {
      byIndex.set(key, {
        prefixLen,
        index: idx,
        fullLen: m[0].length,
        heading: formatHeadingLabel(m[2]),
      });
    }
  }

  return Array.from(byIndex.values()).sort((a, b) => a.index - b.index);
}

const INLINE_TOKEN_RE = /(`[^`\n]+`|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*)/g;

function renderSafeInline(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let key = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      nodes.push(text.slice(lastIndex, idx));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={key++} className="md-inline-code mono">
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={key++}>{renderSafeInline(token.slice(2, -2))}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={key++}>{renderSafeInline(token.slice(1, -1))}</em>);
    } else {
      nodes.push(token);
    }
    lastIndex = idx + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function formatHeadingLabel(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function parseOperationalSections(text: string): ParsedSection[] | null {
  const normalized = text.replace(/\r\n/g, "\n").trim();
  if (!normalized) return null;

  const matches = findOperationalHeadings(normalized);
  if (matches.length === 0) {
    return null;
  }

  const sections: ParsedSection[] = [];
  const firstMatch = matches[0];
  const firstBoundary = firstMatch.index + firstMatch.prefixLen;

  if (firstBoundary > 0) {
    const preamble = normalized.slice(0, firstBoundary).trim();
    if (preamble) {
      sections.push({ heading: null, body: preamble });
    }
  }

  for (let i = 0; i < matches.length; i += 1) {
    const current = matches[i];
    const start = current.index + current.fullLen;
    const end =
      i + 1 < matches.length
        ? matches[i + 1].index + matches[i + 1].prefixLen
        : normalized.length;
    const body = normalized.slice(start, end).trim();
    if (body) {
      sections.push({ heading: current.heading, body });
    }
  }

  return sections.length > 0 ? sections : null;
}

function splitInlineNumberedSteps(body: string): { preamble: string; steps: string[] } | null {
  // Detect sequences like "1) ... 2) ..." or "1. ... 2. ..." (multiline or inline)
  const parenRe = /(^|[\n\s])(\d{1,2})\)\s+/g;
  const parenMatches = Array.from(body.matchAll(parenRe));

  const dotRe = /(^|[\n\s])(\d{1,2})\.\s+(?=[A-Za-z`])/g;
  const dotMatches = Array.from(body.matchAll(dotRe));

  const useMatches =
    parenMatches.length >= 2 && parenMatches[0][2] === "1"
      ? parenMatches
      : dotMatches.length >= 2 && dotMatches[0][2] === "1"
        ? dotMatches
        : null;

  if (!useMatches) return null;

  const firstBoundary = (useMatches[0].index ?? 0) + useMatches[0][1].length;
  const preamble = body.slice(0, firstBoundary).trim();
  const steps: string[] = [];

  for (let i = 0; i < useMatches.length; i += 1) {
    const m = useMatches[i];
    const start = (m.index ?? 0) + m[0].length;
    const end =
      i + 1 < useMatches.length
        ? (useMatches[i + 1].index ?? body.length) + useMatches[i + 1][1].length
        : body.length;
    const stepText = body.slice(start, end).trim().replace(/[;,\s]+$/, "");
    if (stepText) {
      steps.push(stepText);
    }
  }

  return steps.length >= 2 ? { preamble, steps } : null;
}

function renderSectionBody(body: string): ReactNode {
  const numbered = splitInlineNumberedSteps(body);
  if (numbered) {
    return (
      <div className="sd-body">
        {numbered.preamble && <p className="sd-text">{renderSafeInline(numbered.preamble)}</p>}
        <ol className="sd-list sd-list--ordered">
          {numbered.steps.map((step, idx) => (
            <li key={idx}>{renderSafeInline(step)}</li>
          ))}
        </ol>
      </div>
    );
  }

  const lines = body
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  const bulletRe = /^[-*•]\s+(.+)$/;
  if (lines.length >= 2 && lines.every((l) => bulletRe.test(l))) {
    return (
      <ul className="sd-list">
        {lines.map((line, idx) => {
          const match = line.match(bulletRe);
          return <li key={idx}>{renderSafeInline(match ? match[1] : line)}</li>;
        })}
      </ul>
    );
  }

  if (lines.some((l) => /^#{1,3}\s+/.test(l) || bulletRe.test(l) || /^```/.test(l))) {
    return <SimpleMarkdown content={body} />;
  }

  return (
    <p className="sd-text">
      {lines.map((line, idx) => (
        <Fragment key={idx}>
          {idx > 0 && <br />}
          {renderSafeInline(line)}
        </Fragment>
      ))}
    </p>
  );
}

export function StructuredDescription({ text, compact = false }: StructuredDescriptionProps) {
  const trimmed = text.trim();
  if (!trimmed) {
    return <p className="muted">No description provided.</p>;
  }

  const sections = parseOperationalSections(trimmed);
  if (sections) {
    return (
      <div className={`sd-container ${compact ? "sd-container--compact" : ""}`}>
        {sections.map((section, idx) => (
          <div key={idx} className="sd-section">
            {section.heading && <div className="sd-heading">{section.heading}</div>}
            {renderSectionBody(section.body)}
          </div>
        ))}
      </div>
    );
  }

  const numbered = splitInlineNumberedSteps(trimmed);
  if (numbered) {
    return (
      <div className={`sd-container ${compact ? "sd-container--compact" : ""}`}>
        {renderSectionBody(trimmed)}
      </div>
    );
  }

  return (
    <div className={`sd-container ${compact ? "sd-container--compact" : ""}`}>
      <SimpleMarkdown content={trimmed} />
    </div>
  );
}
