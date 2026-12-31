import type { Entry } from "./api";

type Props = {
  entries: Entry[];
  found: Set<string>;
  cited: Set<string>;
  onOpen: (id: string) => void;
};

/** One bar per diary entry, in story order. Height is length; colour is relevance. */
export function Timeline({ entries, found, cited, onOpen }: Props) {
  if (!entries.length) return null;
  const longest = Math.max(...entries.map((e) => e.words));
  const month = (entry: Entry) => entry.label.split(" ")[0];

  return (
    <nav className="timeline" aria-label="Diary entries">
      <ol>
        {entries.map((entry, i) => {
          const state = cited.has(entry.id) ? "cited" : found.has(entry.id) ? "found" : "";
          const firstOfMonth = i === 0 || month(entries[i - 1]) !== month(entry);
          return (
            <li key={entry.id}>
              <button
                className={state}
                title={entry.label}
                aria-label={`Read ${entry.label}${state && `, ${state}`}`}
                onClick={() => onOpen(entry.id)}
              >
                <span style={{ height: `${8 + 92 * Math.sqrt(entry.words / longest)}%` }} />
              </button>
              {firstOfMonth && <small>{month(entry)}</small>}
            </li>
          );
        })}
      </ol>
      <p>
        <i className="found" /> Found <i className="cited" /> Cited in the answer
        <span>Every bar is a diary entry. Select one to read it.</span>
      </p>
    </nav>
  );
}
