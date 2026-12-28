const chatWindow = document.getElementById("chatWindow");
const chatForm = document.getElementById("chatForm");
const userInput = document.getElementById("userInput");

function appendUserMessage(text) {
  const wrapper = document.createElement("div");
  wrapper.className = "msg user";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const p = document.createElement("p");
  p.textContent = text;
  bubble.appendChild(p);
  wrapper.appendChild(bubble);
  chatWindow.appendChild(wrapper);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function appendBotMessage(data) {
  const wrapper = document.createElement("div");
  wrapper.className = "msg bot";
  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const p = document.createElement("p");
  p.textContent = data.answer;
  bubble.appendChild(p);

  if (data.matched_question) {
    const meta = document.createElement("div");
    meta.className = "meta";
    const pct = Math.round((data.confidence || 0) * 100);
    meta.textContent = `Matched: "${data.matched_question}" (${data.category} • ${pct}% confidence)`;
    bubble.appendChild(meta);
  }

  if (Array.isArray(data.suggestions) && data.suggestions.length > 0) {
    const chips = document.createElement("div");
    chips.className = "quick-chips";
    data.suggestions.forEach((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = q;
      btn.addEventListener("click", () => sendMessage(q));
      chips.appendChild(btn);
    });
    bubble.appendChild(chips);
  }

  wrapper.appendChild(bubble);
  chatWindow.appendChild(wrapper);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

async function sendMessage(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

  appendUserMessage(trimmed);
  userInput.value = "";

  try {
    const res = await fetch("api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: trimmed }),
    });
    const data = await res.json();
    appendBotMessage(data);
  } catch (_) {
    appendBotMessage({
      answer: "Unable to reach the chatbot server. Please verify the app is running.",
      suggestions: [],
    });
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(userInput.value);
});

document.querySelectorAll(".chip[data-question]").forEach((btn) => {
  btn.addEventListener("click", () => sendMessage(btn.dataset.question));
});
