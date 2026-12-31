import { useEffect, useRef, useState } from "react";
import { ask, getEntries, getEntry } from "./api";
import type { AskEvent, Entry, Mode, Passage } from "./api";
import { PassageCard } from "./PassageCard";
import { Timeline } from "./Timeline";

const EXAMPLES = [
  "Who refused to sign the petition to fire Charlie?",
  "What does the Algernon-Gordon Effect state?",
  "When does Charlie realize his friends were laughing at him?",
];

const MODES: { value: Mode; label: string }[] = [
  { value: "both", label: "Both" },
  { value: "meaning", label: "Meaning" },
  { value: "keywords", label: "Exact words" },
];

type Part = { text: string } | { passage: number };

type Result = {
  question: string;
  passages: Passage[] | null;
  parts: Part[];
  quotes: Record<number, string[]>;
  error: string | null;
  usage: string | null;
  finished: boolean;
};

const start = (question: string): Result => ({
  question,
  passages: null,
  parts: [],
  quotes: {},
  error: null,
  usage: null,
  finished: false,
});

function apply(result: Result, event: AskEvent): Result {
  switch (event.type) {
    case "passages":
      return { ...result, passages: event.passages };
    case "text":
      return { ...result, parts: [...result.parts, { text: event.text }] };
    case "cite": {
      const quotes = [...(result.quotes[event.passage] ?? []), event.quote];
      return {
        ...result,
        parts: [...result.parts, { passage: event.passage }],
        quotes: { ...result.quotes, [event.passage]: quotes },
      };
    }
    case "error":
      return { ...result, error: event.message, finished: true };
    case "done": {
      const read = event.input_tokens.toLocaleString();
      const written = event.output_tokens.toLocaleString();
      const usage = `${event.model} read ${read} tokens and wrote ${written}.`;
      return { ...result, usage, finished: true };
    }
  }
}

export function App() {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [offline, setOffline] = useState(false);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("both");
  const [result, setResult] = useState<Result | null>(null);
  const [reading, setReading] = useState<Passage[] | null>(null);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    getEntries().then(setEntries, () => setOffline(true));
  }, []);

  async function submit(text: string) {
    if (!text.trim()) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setQuestion(text);
    setReading(null);
    setResult(start(text));
    try {
      for await (const event of ask(text, mode, controller.signal)) {
        if (controller.signal.aborted) return;
        setResult((current) => current && apply(current, event));
      }
    } catch {
      if (controller.signal.aborted) return;
      const message = "Lost the connection to the server. Check that it's running, then ask again.";
      setResult((current) => current && apply(current, { type: "error", message }));
    }
  }

  async function openEntry(id: string) {
    try {
      setReading(await getEntry(id));
    } catch {
      setOffline(true);
    }
  }

  function showPassage(index: number) {
    setReading(null);
    // Wait for the search results to be back on screen before scrolling to one.
    requestAnimationFrame(() => {
      const card = document.getElementById(`passage-${index}`);
      card?.scrollIntoView({ block: "center" });
      card?.focus({ preventScroll: true });
    });
  }

  const found = new Set(result?.passages?.map((p) => p.entry_id));
  const cited = new Set(
    Object.keys(result?.quotes ?? {}).map((n) => result!.passages![Number(n)].entry_id),
  );

  return (
    <>
      <header>
        <h1>Ask Flowers for Algernon</h1>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            submit(question);
          }}
        >
          <label htmlFor="question">Your question about the story</label>
          <div className="ask">
            <input
              id="question"
              value={question}
              maxLength={500}
              autoComplete="off"
              onChange={(event) => setQuestion(event.target.value)}
            />
            <button type="submit">Ask</button>
          </div>
          <fieldset>
            <legend>Search by</legend>
            {MODES.map(({ value, label }) => (
              <label key={value}>
                <input
                  type="radio"
                  name="mode"
                  checked={mode === value}
                  onChange={() => setMode(value)}
                />
                {label}
              </label>
            ))}
          </fieldset>
        </form>
      </header>

      {offline && (
        <p className="error" role="alert">
          Can't reach the server. Start it with <code>uv run uvicorn rag.api:app</code>, then reload.
        </p>
      )}

      <Timeline entries={entries} found={found} cited={cited} onOpen={openEntry} />

      <main>
        <section className="answer">
          {result ? (
            <>
              <h2>{result.question}</h2>
              <p aria-live="polite" aria-busy={!result.finished}>
                {result.parts.map((part, i) =>
                  "text" in part ? (
                    <span key={i}>{part.text}</span>
                  ) : (
                    <button
                      key={i}
                      className="cite"
                      aria-label={`Show passage ${part.passage + 1}`}
                      onClick={() => showPassage(part.passage)}
                    >
                      {part.passage + 1}
                    </button>
                  ),
                )}
                {!result.finished && result.parts.length === 0 && (
                  <span className="waiting">
                    {result.passages ? "Reading the passages…" : "Searching the book…"}
                  </span>
                )}
              </p>
              {result.error && (
                <p className="error" role="alert">
                  {result.error}
                </p>
              )}
              {result.usage && <p className="usage">{result.usage}</p>}
            </>
          ) : (
            <>
              <h2>Try one of these</h2>
              <ul className="examples">
                {EXAMPLES.map((example) => (
                  <li key={example}>
                    <button onClick={() => submit(example)}>{example}</button>
                  </li>
                ))}
              </ul>
              <p>
                Each question is answered on its own, using only passages found in the book. Numbers
                in the answer link to the passage they came from.
              </p>
            </>
          )}
        </section>

        <section className="passages">
          {reading ? (
            <>
              <h2>{reading[0].label}, full entry</h2>
              {result && (
                <button className="link" onClick={() => setReading(null)}>
                  Back to passages found
                </button>
              )}
              {reading.map((passage) => (
                <PassageCard key={passage.id} passage={passage} />
              ))}
            </>
          ) : (
            result?.passages && (
              <>
                <h2>Passages found</h2>
                {result.passages.map((passage, i) => (
                  <PassageCard
                    key={passage.id}
                    passage={passage}
                    index={i}
                    quotes={result.quotes[i]}
                  />
                ))}
              </>
            )
          )}
        </section>
      </main>
    </>
  );
}
