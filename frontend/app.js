(() => {
  const qaFeed = document.getElementById("qa-feed");
  const welcomeCard = document.getElementById("welcome-card");
  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const askBtn = document.getElementById("ask-btn");
  const askBtnLabel = document.getElementById("ask-btn-label");
  const inputAlert = document.getElementById("input-alert");
  const charCount = document.getElementById("char-count");
  const clearBtn = document.getElementById("clear-btn");

  const handbookPill = document.getElementById("handbook-pill");
  const handbookStatusText = document.getElementById("handbook-status-text");
  const llmPill = document.getElementById("llm-pill");
  const llmStatusText = document.getElementById("llm-status-text");

  const sampleFilter = document.getElementById("sample-filter");
  const sampleList = document.getElementById("sample-list");
  const sampleEmptyFallback = document.getElementById("sample-empty-fallback");
  const sampleFilterTerm = document.getElementById("sample-filter-term");
  const askFilteredBtn = document.getElementById("ask-filtered-btn");

  let samples = [];
  let isLoading = false;

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showInputAlert(message) {
    inputAlert.textContent = message;
    inputAlert.classList.remove("hidden");
    questionInput.classList.add("input-invalid");
    questionInput.focus();
  }

  function clearInputAlert() {
    inputAlert.classList.add("hidden");
    questionInput.classList.remove("input-invalid");
  }

  function updateCharCount() {
    charCount.textContent = `${questionInput.value.length} / 1000`;
  }

  function setBusy(busy) {
    isLoading = busy;
    askBtn.disabled = busy;
    askBtnLabel.textContent = busy ? "Checking..." : "Ask";
  }

  function scrollToBottom() {
    qaFeed.scrollTop = qaFeed.scrollHeight;
  }

  function createExchangeElements(questionText) {
    if (welcomeCard) {
      welcomeCard.classList.add("hidden");
    }

    const wrapper = document.createElement("div");
    wrapper.className = "qa-exchange";

    const queryBubble = document.createElement("div");
    queryBubble.className = "query-bubble";
    queryBubble.textContent = questionText;

    const answerCard = document.createElement("div");
    answerCard.className = "answer-card";
    answerCard.innerHTML = `
      <div class="loading-dots">
        <span class="spinner" aria-hidden="true"></span>
        <span>Searching handbook and verifying answer...</span>
      </div>
    `;

    wrapper.appendChild(queryBubble);
    wrapper.appendChild(answerCard);
    qaFeed.appendChild(wrapper);
    scrollToBottom();
    return answerCard;
  }

  function renderSources(sources) {
    if (!Array.isArray(sources) || sources.length === 0) {
      return "";
    }

    const listItems = sources
      .map((src) => {
        const chapter = src.chapter ? escapeHtml(src.chapter) : "Handbook";
        const section = src.section ? escapeHtml(src.section) : "Section";
        const page = src.page_number != null ? ` · Page ${escapeHtml(src.page_number)}` : "";
        const score =
          typeof src.score === "number" ? ` · Match ${(src.score * 100).toFixed(1)}%` : "";
        return `
          <li class="source-item">
            <strong>${section}</strong> (${chapter}${page}${score})
          </li>
        `;
      })
      .join("");

    return `
      <div class="sources-box">
        <button type="button" class="sources-toggle">
          Show retrieved sources (${sources.length})
        </button>
        <ul class="sources-list hidden">
          ${listItems}
        </ul>
      </div>
    `;
  }

  function renderAnswerCard(card, payload) {
    const status = payload.status || "answered";
    const isAskHr =
      Boolean(payload.ask_hr) ||
      status === "insufficient_context" ||
      (!payload.section && String(payload.answer || "").toLowerCase().includes("ask hr") && status !== "service_error");

    card.classList.remove("is-answered", "is-ask-hr", "is-error");

    if (status === "service_error") {
      card.classList.add("is-error");
      card.innerHTML = `
        <div class="answer-header">
          <span class="badge badge-error">Service Unavailable</span>
          ${payload.model ? `<span class="model-tag">Model: ${escapeHtml(payload.model)}</span>` : ""}
        </div>
        <div class="answer-body">${escapeHtml(payload.answer || "Could not reach the LLM service.")}</div>
        <p class="ask-hr-note" style="margin-top:8px;color:#991b1b;">
          Tip: Make sure Ollama is running (<code>ollama serve</code>) and the configured model is pulled.
        </p>
      `;
      scrollToBottom();
      return;
    }

    if (isAskHr) {
      card.classList.add("is-ask-hr");
      card.innerHTML = `
        <div class="answer-header">
          <span class="badge badge-ask-hr">Not in Handbook · Ask HR</span>
        </div>
        <p class="ask-hr-main">${escapeHtml(payload.answer || "Please ask HR")}</p>
        <p class="ask-hr-note">
          This topic was not found in the active employee handbook, so I will not guess.
          Please contact HR for an official answer.
        </p>
      `;
      scrollToBottom();
      return;
    }

    card.classList.add("is-answered");
    const sectionLabel = payload.section ? `Section: ${escapeHtml(payload.section)}` : "Handbook Policy";
    const modelLabel = payload.model ? `Model: ${escapeHtml(payload.model)}` : "";

    card.innerHTML = `
      <div class="answer-header">
        <span class="badge badge-section">${sectionLabel}</span>
        ${modelLabel ? `<span class="model-tag">${modelLabel}</span>` : ""}
      </div>
      <div class="answer-body">${escapeHtml(payload.answer || "")}</div>
      ${renderSources(payload.sources)}
    `;

    const toggleBtn = card.querySelector(".sources-toggle");
    const sourcesList = card.querySelector(".sources-list");
    if (toggleBtn && sourcesList) {
      toggleBtn.addEventListener("click", () => {
        const isHidden = sourcesList.classList.toggle("hidden");
        toggleBtn.textContent = isHidden
          ? `Show retrieved sources (${payload.sources.length})`
          : `Hide retrieved sources (${payload.sources.length})`;
        scrollToBottom();
      });
    }
    scrollToBottom();
  }

  async function submitQuestion(rawQuestion) {
    const cleaned = String(rawQuestion || "").trim();
    if (!cleaned) {
      showInputAlert("No query provided — please enter your HR question below.");
      return;
    }
    if (isLoading) {
      return;
    }

    clearInputAlert();
    setBusy(true);
    const card = createExchangeElements(cleaned);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: cleaned }),
      });

      const payload = await response.json();
      if (response.status === 400 && payload.status === "empty_question") {
        card.closest(".qa-exchange").remove();
        showInputAlert(payload.error || "Please enter your HR question.");
        return;
      }

      renderAnswerCard(card, payload);
      questionInput.value = "";
      updateCharCount();
    } catch (err) {
      renderAnswerCard(card, {
        status: "service_error",
        answer: `Could not communicate with the backend server: ${err.message}`,
      });
    } finally {
      setBusy(false);
      questionInput.focus();
    }
  }

  function renderSampleList(filterText = "") {
    const query = filterText.trim().toLowerCase();
    const filtered = samples.filter((item) => {
      if (!query) return true;
      const qMatch = item.question.toLowerCase().includes(query);
      const sMatch = item.section && String(item.section).toLowerCase().includes(query);
      return qMatch || sMatch;
    });

    sampleList.innerHTML = "";
    if (filtered.length === 0 && query) {
      sampleEmptyFallback.classList.remove("hidden");
      sampleFilterTerm.textContent = filterText.trim();
      return;
    }

    sampleEmptyFallback.classList.add("hidden");
    filtered.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = item.section === null ? "sample-chip out-of-scope" : "sample-chip";
      btn.setAttribute("role", "listitem");

      const qSpan = document.createElement("span");
      qSpan.textContent = item.question;

      const metaSpan = document.createElement("span");
      metaSpan.className = "sample-meta";
      metaSpan.textContent = item.section ? `Expected section: ${item.section}` : "Expected: Please ask HR";

      btn.appendChild(qSpan);
      btn.appendChild(metaSpan);
      btn.addEventListener("click", () => {
        questionInput.value = item.question;
        updateCharCount();
        submitQuestion(item.question);
      });
      sampleList.appendChild(btn);
    });
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();

      if (data.handbook && data.handbook.exists) {
        handbookPill.className = "status-pill status-ok";
        handbookStatusText.textContent = `Handbook: ${data.handbook.filename}`;
      } else {
        handbookPill.className = "status-pill status-warn";
        handbookStatusText.textContent = "Handbook missing";
      }

      if (data.llm && data.llm.available) {
        llmPill.className = "status-pill status-ok";
        llmStatusText.textContent = `LLM: ${data.llm.model} (Online)`;
      } else {
        llmPill.className = "status-pill status-warn";
        const model = data.llm && data.llm.model ? data.llm.model : "Ollama";
        llmStatusText.textContent = `LLM: ${model} (Offline)`;
      }
    } catch {
      handbookPill.className = "status-pill status-warn";
      handbookStatusText.textContent = "Server unreachable";
      llmPill.className = "status-pill status-warn";
      llmStatusText.textContent = "LLM: Unknown";
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      samples = Array.isArray(data.samples) ? data.samples : [];
      renderSampleList();
    } catch {
      samples = [];
      renderSampleList();
    }
  }

  askForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(questionInput.value);
  });

  questionInput.addEventListener("input", () => {
    updateCharCount();
    if (questionInput.value.trim()) {
      clearInputAlert();
    }
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion(questionInput.value);
    }
  });

  sampleFilter.addEventListener("input", () => {
    renderSampleList(sampleFilter.value);
  });

  askFilteredBtn.addEventListener("click", () => {
    const query = sampleFilter.value.trim();
    if (!query) {
      showInputAlert("No query provided — please enter your HR question below.");
      return;
    }
    questionInput.value = query;
    updateCharCount();
    submitQuestion(query);
  });

  document.querySelectorAll(".sidebar-footer .sample-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-question") || "";
      questionInput.value = q;
      updateCharCount();
      submitQuestion(q);
    });
  });

  clearBtn.addEventListener("click", () => {
    qaFeed.querySelectorAll(".qa-exchange").forEach((el) => el.remove());
    if (welcomeCard) {
      welcomeCard.classList.remove("hidden");
    }
    clearInputAlert();
    questionInput.focus();
  });

  updateCharCount();
  loadHealth();
  loadSamples();
})();
