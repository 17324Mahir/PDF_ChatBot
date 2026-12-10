const byId = (id) => document.getElementById(id);
const historyItems = [];
let selected = -1;
let displayedSources = null;
let previewRevision = null;
const previews = new Map();

function evidencePreview({ section, pdf_page, type, label }) {
  const key = new URLSearchParams({ section, pdf_page, type, label }).toString();
  if (!previews.has(key)) {
    const pending = fetch("/evidence?" + key).then((response) => {
      if (!response.ok) throw Error("Preview unavailable");
      return response.json();
    });
    previews.set(key, pending);
    if (previews.size > 96) previews.delete(previews.keys().next().value);
    pending.catch(() => {
      if (previews.get(key) === pending) previews.delete(key);
    });
  }
  return previews.get(key);
}

function node(tag, text) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  return element;
}

async function renderSource(source, container) {
  const block = node("section");
  block.className = "source";
  block.append(node("h3", source.label || source.section));
  const pageLabel = source.page == null ? "Unnumbered page" : "Book p. " + source.page;
  const link = node(
    "a",
    (source.label ? source.section + " · " : "") + pageLabel + " ↗",
  );
  link.href = "/book.pdf#page=" + source.pdf_page;
  link.target = "_blank";
  link.rel = "noopener";
  block.append(link);
  container.append(block);
  try {
    const evidence = await evidencePreview(source);
    if (evidence.image) {
      const img = node("img");
      img.src = evidence.image;
      img.alt = evidence.text;
      block.append(img);
    } else if (evidence.rows?.length) {
      const wrap = node("div");
      wrap.className = "tablewrap";
      const table = node("table");
      evidence.rows.forEach((row, index) => {
        const tr = node("tr");
        row.forEach((value) => tr.append(node(index ? "td" : "th", value)));
        table.append(tr);
      });
      wrap.append(table);
      block.append(wrap);
    } else {
      const details = node("details");
      details.append(
        node("summary", "Read source passage"),
        node("p", evidence.text),
      );
      block.append(details);
    }
  } catch {
    block.append(node("p", "Preview unavailable. Open the linked PDF page."));
  }
}

function showSources(sources) {
  const key = JSON.stringify(sources);
  if (key === displayedSources) return;
  displayedSources = key;
  const container = byId("sources");
  container.replaceChildren();
  if (sources === null) {
    container.append(node("p", "Looking for supporting pages…"));
  } else if (!sources.length) {
    container.append(node("p", "No supporting passage was cited."));
  } else {
    for (const source of sources) renderSource(source, container);
  }
}

function show(index) {
  selected = index;
  const item = historyItems[index];
  byId("examples").hidden = true;
  byId("result").hidden = false;
  byId("asked").textContent = item.question;
  byId("answer").textContent = item.answer;
  byId("meta").textContent =
    item.elapsed.toFixed(1) +
    " s · " +
    item.sources.length +
    (item.sources.length === 1 ? " source" : " sources");
  showSources(item.sources);
  const past = byId("past");
  past.replaceChildren();
  historyItems.forEach((old, i) => {
    if (i === selected) return;
    const button = node("button", old.question);
    button.onclick = () => {
      byId("question").value = old.question;
      show(i);
    };
    past.prepend(button);
  });
  byId("history").hidden = historyItems.length < 2;
}

// NDJSON records may be split across network reads, including within a UTF-8 character.
async function* answerEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (line.trim()) yield JSON.parse(line);
      }
      if (done) {
        if (buffer.trim()) yield JSON.parse(buffer);
        return;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

byId("form").onsubmit = async (event) => {
  event.preventDefault();
  if (byId("submit").disabled) return;
  const question = byId("question").value.trim();
  if (!question) {
    byId("status").textContent = "Enter a question.";
    return;
  }
  byId("submit").disabled = true;
  byId("status").textContent = "Finding supporting pages…";
  byId("examples").hidden = true;
  byId("history").hidden = true;
  byId("result").hidden = true;
  byId("asked").textContent = question;
  byId("answer").textContent = "";
  byId("meta").textContent = "";
  showSources(null);
  const started = performance.now();
  try {
    const response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw Error(
        typeof error.detail === "string"
          ? error.detail
          : "The server could not answer. Try again.",
      );
    }
    const revision = response.headers.get("X-Book-Revision");
    if (revision !== previewRevision) {
      previews.clear();
      displayedSources = null;
      previewRevision = revision;
    }
    let result;
    const citations = new Map();
    for await (const message of answerEvents(response)) {
      if (message.event === "error") throw Error(message.message);
      if (message.event === "done") {
        result = message;
        break;
      }
      if (message.event === "delta" && message.text) {
        byId("result").hidden = false;
        byId("answer").append(document.createTextNode(message.text));
        byId("status").textContent = "Answering…";
        for (const source of message.sources ?? []) {
          citations.set(JSON.stringify(source), source);
        }
        if (citations.size) showSources([...citations.values()]);
      }
    }
    if (!result) throw Error("The answer was interrupted. Please try again.");
    historyItems.push({
      answer: result.answer,
      sources: result.sources,
      question,
      elapsed: (performance.now() - started) / 1000,
    });
    show(historyItems.length - 1);
    byId("status").textContent = "";
  } catch (error) {
    if (selected >= 0) {
      show(selected);
    } else {
      byId("result").hidden = true;
      byId("examples").hidden = false;
      displayedSources = null;
      byId("sources").replaceChildren(node("p", "Ask a question to see its source pages."));
    }
    byId("status").textContent =
      error.message || "Could not reach the chatbot.";
  } finally {
    byId("submit").disabled = false;
  }
};

for (const button of byId("examples").querySelectorAll("button")) {
  button.onclick = () => {
    byId("question").value = button.textContent;
    byId("form").requestSubmit();
  };
}
