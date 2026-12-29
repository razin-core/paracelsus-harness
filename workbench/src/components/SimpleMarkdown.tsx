import type { ReactNode } from "react";

interface SimpleMarkdownProps {
  text: string;
  className?: string;
}

/**
 * Lightweight, zero-dependency, XSS-safe Markdown renderer (pure React nodes, no HTML injection).
 * Supports headings, GitHub-style alerts ([!IMPORTANT]/[WARNING]), GFM tables, lists, **bold**, and `code`.
 * Security invariant: `[text](url)` links are intentionally NOT parsed into `<a>` elements, so
 * unsafe URL schemes (`javascript:`, `data:`, `vbscript:`) always render as inert plain text.
 * If link rendering is ever added in the future, strictly allow only `https://` and `http://`.
 */
function renderInline(line: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let partIdx = 0;

  while ((match = tokenRe.exec(line)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(line.slice(lastIdx, match.index));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={`${keyPrefix}-b-${partIdx++}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={`${keyPrefix}-c-${partIdx++}`} className="md-inline-code mono">
          {token.slice(1, -1)}
        </code>
      );
    }
    lastIdx = match.index + token.length;
  }
  if (lastIdx < line.length) {
    nodes.push(line.slice(lastIdx));
  }
  return nodes;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((c) => c.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$/.test(trimmed);
}

export function SimpleMarkdown({ text, className = "" }: SimpleMarkdownProps) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Headings (#, ##, ###)
    const hMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      const level = hMatch[1].length;
      const content = renderInline(hMatch[2], `h-${i}`);
      if (level === 1) blocks.push(<h1 key={`b-${i}`} className="md-h1">{content}</h1>);
      else if (level === 2) blocks.push(<h2 key={`b-${i}`} className="md-h2">{content}</h2>);
      else blocks.push(<h3 key={`b-${i}`} className="md-h3">{content}</h3>);
      i++;
      continue;
    }

    // Blockquote / GitHub alert (> [!IMPORTANT] / > [!WARNING])
    if (trimmed.startsWith(">")) {
      const quoteLines: string[] = [];
      const start = i;
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      const joined = quoteLines.join(" ");
      const isWarn = joined.startsWith("[!WARNING]");
      const isImp = joined.startsWith("[!IMPORTANT]");
      const cleanText = joined.replace(/^\[!(WARNING|IMPORTANT|NOTE)\]\s*/, "");
      blocks.push(
        <blockquote
          key={`b-${start}`}
          className={`md-callout${isWarn ? " md-callout-warn" : isImp ? " md-callout-imp" : ""}`}
        >
          {renderInline(cleanText, `q-${start}`)}
        </blockquote>
      );
      continue;
    }

    // GFM Table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const start = i;
      const headers = splitTableRow(lines[i]);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      blocks.push(
        <div key={`b-${start}`} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {headers.map((h, ci) => (
                  <th key={ci}>{renderInline(h, `th-${start}-${ci}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, ri) => (
                <tr key={ri}>
                  {headers.map((_, ci) => (
                    <td key={ci}>{renderInline(row[ci] ?? "", `td-${start}-${ri}-${ci}`)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Unordered list (* or -)
    if (/^[-*]\s+/.test(trimmed)) {
      const start = i;
      const items: ReactNode[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        const itemText = lines[i].trim().replace(/^[-*]\s+/, "");
        items.push(<li key={`li-${i}`}>{renderInline(itemText, `ul-${i}`)}</li>);
        i++;
      }
      blocks.push(<ul key={`b-${start}`} className="md-list">{items}</ul>);
      continue;
    }

    // Ordered list (1. 2. ...)
    if (/^\d+\.\s+/.test(trimmed)) {
      const start = i;
      const items: ReactNode[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        const itemText = lines[i].trim().replace(/^\d+\.\s+/, "");
        items.push(<li key={`oli-${i}`}>{renderInline(itemText, `ol-${i}`)}</li>);
        i++;
      }
      blocks.push(<ol key={`b-${start}`} className="md-list md-olist">{items}</ol>);
      continue;
    }

    // Paragraph (collect consecutive plain lines)
    const start = i;
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^(#{1,3}\s+|>|[-*]\s+|\d+\.\s+)/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    blocks.push(
      <p key={`b-${start}`} className="md-p">
        {renderInline(paraLines.join(" "), `p-${start}`)}
      </p>
    );
  }

  return <div className={`md-root ${className}`.trim()}>{blocks}</div>;
}
