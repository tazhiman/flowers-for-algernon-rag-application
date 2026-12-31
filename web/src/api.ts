export type Mode = "both" | "meaning" | "keywords";

export type Entry = { id: string; label: string; words: number };

export type Passage = {
  id: string;
  entry_id: string;
  label: string;
  page: number;
  text: string;
  meaning_rank?: number | null;
  keyword_rank?: number | null;
};

export type AskEvent =
  | { type: "passages"; passages: Passage[] }
  | { type: "text"; text: string }
  | { type: "cite"; passage: number; quote: string }
  | { type: "done"; model: string; input_tokens: number; output_tokens: number }
  | { type: "error"; message: string };

async function get<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  return response.json();
}

export const getEntries = () => get<Entry[]>("/api/entries");
export const getEntry = (id: string) => get<Passage[]>(`/api/entries/${id}`);

/** Ask a question. The server sends one JSON object per line as the answer is written. */
export async function* ask(
  question: string,
  mode: Mode,
  signal: AbortSignal,
): AsyncGenerator<AskEvent> {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode }),
    signal,
  });
  if (!response.ok || !response.body) throw new Error(`/api/ask returned ${response.status}`);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop()!;
    for (const line of lines) yield JSON.parse(line);
  }
}
