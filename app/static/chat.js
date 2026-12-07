const byId = (id) => document.getElementById(id);
const historyItems = [];
let selected = -1;

function node(tag, text) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  return element;
}

async function renderSource(source, container) {
  const block = node("section");
  block.className = "source";
  block.append(node("h3", source.label || source.section));
  const link = node(
    "a",
    (source.label ? source.section + " · " : "") +
      "PDF p. " +
      source.page +
      " ↗",
  );
  link.href = "/book.pdf#page=" + source.page;
  link.target = "_blank";
  link.rel = "noopener";
  block.append(link);
  container.append(block);
  try {
    const response = await fetch("/evidence?" + new URLSearchParams(source));
    if (!response.ok) throw Error();
    const evidence = await response.json();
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
  const container = byId("sources");
  container.replaceChildren();
  if (!item.sources.length)
    container.append(node("p", "No supporting passage was cited."));
  for (const source of item.sources) renderSource(source, container);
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

byId("form").onsubmit = async (event) => {
  event.preventDefault();
  if (byId("submit").disabled) return;
  const question = byId("question").value.trim();
  if (!question) {
    byId("status").textContent = "Enter a question.";
    return;
  }
  byId("submit").disabled = true;
  byId("status").textContent = "Reading the book…";
  const started = performance.now();
  try {
    const response = await fetch("/ask", {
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
    const result = await response.json();
    historyItems.push({
      ...result,
      question,
      elapsed: (performance.now() - started) / 1000,
    });
    show(historyItems.length - 1);
    byId("status").textContent = "";
  } catch (error) {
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
