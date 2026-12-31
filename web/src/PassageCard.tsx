import type { Passage } from "./api";

/** Split text so that every quoted stretch can be highlighted. */
function highlight(text: string, quotes: string[]) {
  const marked = new Array<boolean>(text.length).fill(false);
  for (const quote of quotes.map((q) => q.trim()).filter(Boolean)) {
    const at = text.indexOf(quote);
    if (at >= 0) marked.fill(true, at, at + quote.length);
  }
  const pieces: { text: string; marked: boolean }[] = [];
  for (let i = 0; i < text.length; i++) {
    const last = pieces.at(-1);
    if (last && last.marked === marked[i]) last.text += text[i];
    else pieces.push({ text: text[i], marked: marked[i] });
  }
  return pieces.map((piece, i) =>
    piece.marked ? <mark key={i}>{piece.text}</mark> : <span key={i}>{piece.text}</span>,
  );
}

const place = (rank?: number | null) => (rank ? `#${rank}` : "not in top 20");

type Props = { passage: Passage; index?: number; quotes?: string[] };

export function PassageCard({ passage, index, quotes = [] }: Props) {
  const ranked = index !== undefined;
  return (
    <article
      id={ranked ? `passage-${index}` : undefined}
      tabIndex={-1}
      className={quotes.length ? "cited" : undefined}
    >
      <h3>
        {ranked && <span className="number">{index + 1}</span>}
        {passage.label}, page {passage.page}
      </h3>
      <p className="book">{highlight(passage.text, quotes)}</p>
      {ranked && (
        <p className="ranks">
          Meaning {place(passage.meaning_rank)}, exact words {place(passage.keyword_rank)}
        </p>
      )}
    </article>
  );
}
