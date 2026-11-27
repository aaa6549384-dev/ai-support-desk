const $ = (id) => document.getElementById(id);
const statuses = {open: "Открыта", in_progress: "В работе", closed: "Закрыта"};
const categories = {access: "Доступ", network: "Сеть", hardware: "Оборудование", software: "Программы", other: "Другое"};
const priorities = {low: "Низкий", medium: "Средний", high: "Высокий"};
const pages = {tickets: "Заявки", chat: "AI-ассистент", documents: "База знаний"};
const TOKEN_KEY = "ai-support-desk.session";

const state = {
  token: "", user: null, session: 0, authMode: "login", view: "tickets",
  tickets: [], ticketStatus: "", ticketLoading: false, ticketLoaded: false, ticketRequest: 0,
  editingId: null, ticketBusy: false, deleteBusy: false,
  documents: [], documentLoading: false, documentsLoaded: false, documentBusy: false,
  chatBusy: false, chatAvailability: null, sourceRequest: 0,
};

class SessionChanged extends Error {}

function node(tag, className = "", text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function button(text, className, onClick) {
  const element = node("button", className, text);
  element.type = "button";
  element.addEventListener("click", onClick);
  return element;
}

function putToken(token) {
  state.token = token;
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // The session still works in memory if browser storage is unavailable.
  }
}

function storedToken() {
  try {
    return sessionStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

function message(id, text = "", error = false) {
  const element = $(id);
  element.textContent = text;
  element.classList.toggle("error", error);
  element.hidden = !text;
}

let toastTimer;
function toast(text) {
  clearTimeout(toastTimer);
  message("toast", text);
  toastTimer = setTimeout(() => message("toast"), 3500);
}

function apiError(status, detail) {
  const known = {
    "Invalid username or password": "Проверьте имя пользователя и пароль.",
    "Username already registered": "Это имя уже занято. Попробуйте войти или выберите другое.",
    "Ticket not found": "Заявка недоступна. Обновите список.",
    "Source fragment not found": "Фрагмент больше недоступен.",
    "Document is empty": "В документе нет текста.",
    "Text files must use UTF-8": "Сохраните текстовый файл в кодировке UTF-8.",
    "Invalid PDF signature": "Не удалось распознать PDF. Проверьте файл.",
    "The answer provider is unavailable": "AI-сервис временно недоступен. Попробуйте позже.",
  };
  if (typeof detail === "string" && Object.hasOwn(known, detail)) return known[detail];
  if (typeof detail === "string" && detail.includes("python -m app.ai.embedding_assets")) {
    return "Локальная модель поиска недоступна. Проверьте файлы модели на сервере.";
  }
  const defaults = {
    401: "Войдите в систему, чтобы продолжить.", 403: "У вас нет доступа к этому действию.",
    404: "Объект недоступен. Обновите страницу.", 409: "Обновите данные и попробуйте ещё раз.",
    413: "Размер файла превышает 5 МиБ.", 415: "Выберите корректный PDF, TXT или Markdown.",
    422: "Проверьте введённые данные или содержимое файла.", 429: "Слишком много запросов. Попробуйте позже.",
    503: "Сервис временно недоступен. Попробуйте позже.",
  };
  return defaults[status] || `Запрос не выполнен (HTTP ${status}).`;
}

async function api(path, {method = "GET", body, anonymous = false} = {}) {
  const session = state.session;
  const headers = new Headers({Accept: "application/json"});
  if (!anonymous && state.token) headers.set("Authorization", `Bearer ${state.token}`);
  if (body !== undefined && !(body instanceof FormData) && !(body instanceof URLSearchParams)) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, {method, headers, body, cache: "no-store"});
  } catch {
    if (session !== state.session) throw new SessionChanged();
    throw new Error("Не удалось связаться с сервером. Проверьте, что FastAPI запущен.");
  }
  const payload = response.status === 204 ? null : await response.json().catch(() => null);
  if (session !== state.session) throw new SessionChanged();
  if (response.status === 401 && !anonymous) {
    showSignedOut("Сессия завершилась. Войдите снова.");
    throw new SessionChanged();
  }
  if (!response.ok) throw new Error(apiError(response.status, payload?.detail));
  if (payload === null && response.status !== 204) throw new Error("Сервер вернул неожиданный ответ.");
  return payload;
}

function reportError(id, error) {
  if (!(error instanceof SessionChanged)) message(id, error.message, true);
}

function setAuthMode(mode) {
  state.authMode = mode;
  const registering = mode === "register";
  $("auth-title").textContent = registering ? "Создать аккаунт" : "Вход в систему";
  $("auth-description").textContent = registering ? "Укажите имя и пароль не короче 8 символов." : "Войдите, чтобы открыть рабочее пространство.";
  $("auth-submit").textContent = registering ? "Создать аккаунт" : "Войти";
  $("auth-switch-label").textContent = registering ? "Уже есть аккаунт?" : "Нет аккаунта?";
  $("auth-switch").textContent = registering ? "Войти" : "Зарегистрироваться";
  $("auth-password").autocomplete = registering ? "new-password" : "current-password";
  $("auth-password").minLength = registering ? 8 : 1;
  message("auth-message");
}

function setAuthBusy(busy) {
  $("auth-submit").disabled = busy;
  $("auth-switch").disabled = busy;
}

function showSignedOut(reason = "") {
  state.session += 1;
  putToken("");
  Object.assign(state, {
    user: null, tickets: [], ticketLoaded: false, ticketLoading: false,
    ticketBusy: false, deleteBusy: false, editingId: null, chatBusy: false, chatAvailability: null,
    documents: [], documentsLoaded: false, documentBusy: false, documentLoading: false,
  });
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close();
  for (const id of ["ticket-rows", "chat-history", "document-rows"]) $(id).replaceChildren();
  $("chat-history").hidden = true;
  $("chat-question").value = "";
  $("chat-send").disabled = false;
  renderChatAvailability();
  $("ticket-form").reset();
  $("auth-form").reset();
  $("delete-description").textContent = "";
  $("source-text").textContent = "";
  $("source-meta").textContent = "";
  $("document-file").value = "";
  resetTicketFilters();
  renderTickets();
  renderDocuments();
  $("workspace").hidden = true;
  $("auth-view").hidden = false;
  setAuthMode("login");
  setAuthBusy(false);
  clearTimeout(toastTimer);
  message("toast");
  message("auth-message", reason, Boolean(reason));
  $("auth-username").focus();
}

function showWorkspace(user) {
  state.user = user;
  const admin = user.role === "admin";
  $("account-name").textContent = user.username;
  $("account-role").textContent = admin ? "Администратор" : "Пользователь";
  $("account-avatar").textContent = Array.from(user.username).slice(0, 2).join("").toLocaleUpperCase("ru");
  $("documents-nav").hidden = !admin;
  $("tickets-scope").textContent = admin ? "Обращения всех пользователей IT-поддержки" : "Ваши обращения в IT-поддержку";
  $("auth-view").hidden = true;
  $("workspace").hidden = false;
  $("auth-form").reset();
  showView("tickets");
  $("create-ticket").focus();
}

function showView(view) {
  if (!state.user || (view === "documents" && state.user.role !== "admin")) return;
  state.view = view;
  for (const key of Object.keys(pages)) $("page-" + key).hidden = key !== view;
  for (const link of document.querySelectorAll("[data-view]")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("current-section").textContent = pages[view];
  if (view === "tickets" && !state.ticketLoaded) void loadTickets();
  if (view === "chat") void loadChatAvailability();
  if (view === "documents" && !state.documentsLoaded) void loadDocuments();
}

async function logIn(event) {
  event.preventDefault();
  const session = state.session;
  const username = $("auth-username").value.trim();
  const password = $("auth-password").value;
  setAuthBusy(true);
  message("auth-message");
  try {
    if (state.authMode === "register") {
      await api("/auth/register", {method: "POST", body: {username, password}, anonymous: true});
      setAuthMode("login");
    }
    const {access_token: token} = await api("/auth/token", {
      method: "POST", body: new URLSearchParams({username, password}), anonymous: true,
    });
    putToken(token);
    showWorkspace(await api("/auth/me"));
  } catch (error) {
    if (session === state.session) {
      putToken("");
      reportError("auth-message", error);
    }
  } finally {
    if (session === state.session) setAuthBusy(false);
  }
}

function addOptions(id, labels) {
  for (const [value, label] of Object.entries(labels)) {
    const option = node("option", "", label);
    option.value = value;
    $(id).append(option);
  }
}

function badge(text, kind) {
  return node("span", `badge ${kind}`, text);
}

function resetTicketFilters() {
  state.ticketStatus = "";
  for (const id of ["ticket-search", "filter-category", "filter-priority"]) $(id).value = "";
}

function renderTickets() {
  const counts = {open: 0, in_progress: 0, closed: 0};
  for (const item of state.tickets) if (Object.hasOwn(counts, item.status)) counts[item.status]++;
  $("count-all").textContent = state.ticketLoaded ? state.tickets.length : "—";
  for (const [key, count] of Object.entries(counts)) $("count-" + key).textContent = state.ticketLoaded ? count : "—";
  for (const card of document.querySelectorAll("[data-status]")) {
    card.setAttribute("aria-pressed", String(card.dataset.status === state.ticketStatus));
  }
  const query = $("ticket-search").value.toLocaleLowerCase("ru").trim();
  const category = $("filter-category").value;
  const priority = $("filter-priority").value;
  const filtered = state.tickets.filter((ticket) =>
    (!state.ticketStatus || ticket.status === state.ticketStatus) &&
    (!category || ticket.category === category) && (!priority || ticket.priority === priority) &&
    (!query || `#${ticket.id} ${ticket.title} ${ticket.description}`.toLocaleLowerCase("ru").includes(query)),
  );
  const rows = document.createDocumentFragment();
  for (const ticket of filtered) {
    const row = node("tr");
    const title = node("td");
    title.append(button(ticket.title, "text-button row-title", () => openTicket(ticket)), node("span", "row-description", ticket.description));
    const priorityCell = node("td", "priority-column");
    priorityCell.append(node("span", `priority ${Object.hasOwn(priorities, ticket.priority) ? ticket.priority : ""}`, priorities[ticket.priority] || "—"));
    const status = node("td");
    status.append(badge(statuses[ticket.status] || "—", Object.hasOwn(statuses, ticket.status) ? ticket.status : ""));
    const actions = node("td");
    const open = button("›", "button quiet row-arrow", () => openTicket(ticket));
    open.setAttribute("aria-label", `Открыть заявку №${ticket.id}`);
    actions.append(open);
    row.append(node("td", "id-cell", `#${ticket.id}`), title, node("td", "category-column", categories[ticket.category] || "—"), priorityCell, status, actions);
    rows.append(row);
  }
  $("ticket-rows").replaceChildren(rows);
  $("ticket-table").hidden = !filtered.length;
  $("ticket-footer").hidden = !filtered.length;
  $("ticket-footer").textContent = `Показано ${filtered.length} из ${state.tickets.length}`;
  $("ticket-empty").hidden = !state.ticketLoaded || Boolean(filtered.length);
  const noTickets = state.tickets.length === 0;
  $("ticket-empty-title").textContent = noTickets ? "Заявок пока нет" : "Заявки не найдены";
  $("ticket-empty-description").textContent = noTickets ? "Создайте первое обращение в IT-поддержку." : "Измените условия поиска или сбросьте фильтры.";
  $("ticket-empty-action").textContent = noTickets ? "Создать заявку" : "Сбросить фильтры";
}

async function loadTickets({force = false} = {}) {
  if ((state.ticketLoading && !force) || !state.user) return;
  const session = state.session;
  const request = ++state.ticketRequest;
  state.ticketLoading = true;
  $("refresh-tickets").disabled = true;
  message("ticket-list-message", "Загружаем заявки…");
  try {
    const tickets = await api("/tickets/");
    if (request !== state.ticketRequest) return;
    state.tickets = tickets.sort((a, b) => b.id - a.id);
    state.ticketLoaded = true;
    renderTickets();
    message("ticket-list-message");
  } catch (error) {
    if (request === state.ticketRequest) reportError("ticket-list-message", error);
  } finally {
    if (session === state.session && request === state.ticketRequest) {
      state.ticketLoading = false;
      $("refresh-tickets").disabled = false;
    }
  }
}

function setTicketBusy(busy) {
  state.ticketBusy = busy;
  for (const id of ["classify-ticket", "save-ticket", "delete-ticket"]) $(id).disabled = busy;
}

function openTicket(ticket = null) {
  state.editingId = ticket?.id ?? null;
  $("ticket-dialog-title").textContent = ticket ? `Заявка №${ticket.id}` : "Новая заявка";
  $("ticket-title").value = ticket?.title ?? "";
  $("ticket-description").value = ticket?.description ?? "";
  $("ticket-category").value = ticket?.category ?? "";
  $("ticket-priority").value = ticket?.priority ?? "";
  $("ticket-status").value = ticket?.status ?? "open";
  $("ticket-status-label").hidden = !ticket;
  $("delete-ticket").hidden = !ticket;
  $("save-ticket").textContent = ticket ? "Сохранить" : "Создать заявку";
  message("ticket-form-message");
  message("classification-message");
  setTicketBusy(false);
  $("ticket-dialog").showModal();
  $(ticket ? "ticket-title" : "ticket-description").focus();
}

async function classifyTicket() {
  const description = $("ticket-description").value.trim();
  if (!description || description.length > 4000) {
    message("classification-message", "Для предложения AI введите описание до 4000 символов.", true);
    $("ticket-description").focus();
    return;
  }
  const session = state.session;
  const values = ["ticket-title", "ticket-category", "ticket-priority"];
  const original = values.map((id) => $(id).value);
  setTicketBusy(true);
  message("classification-message", "Готовим предложение…");
  try {
    const suggestion = await api("/tickets/classify", {method: "POST", body: {description}});
    if (description !== $("ticket-description").value.trim()) {
      message("classification-message", "Описание изменилось. Можно запросить предложение заново.");
      return;
    }
    [suggestion.title, suggestion.category, suggestion.priority].forEach((value, index) => {
      if ($(values[index]).value === original[index]) $(values[index]).value = value;
    });
    message("classification-message", "Проверьте предложенные поля перед сохранением.");
  } catch (error) {
    reportError("classification-message", error);
  } finally {
    if (session === state.session) setTicketBusy(false);
  }
}

async function saveTicket(event) {
  event.preventDefault();
  if (state.ticketBusy) return;
  const body = {
    title: $("ticket-title").value.trim(), description: $("ticket-description").value.trim(),
    category: $("ticket-category").value || null, priority: $("ticket-priority").value || null,
  };
  if (body.title.length < 3 || !body.description) {
    message("ticket-form-message", "Введите заголовок от 3 символов и описание.", true);
    return;
  }
  const id = state.editingId;
  const session = state.session;
  if (id !== null) body.status = $("ticket-status").value;
  setTicketBusy(true);
  message("ticket-form-message");
  try {
    await api(id === null ? "/tickets/" : `/tickets/${id}`, {method: id === null ? "POST" : "PATCH", body});
    $("ticket-dialog").close();
    if (id === null) resetTicketFilters();
    toast(id === null ? "Заявка создана" : "Изменения сохранены");
    await loadTickets({force: true});
  } catch (error) {
    reportError("ticket-form-message", error);
  } finally {
    if (session === state.session) setTicketBusy(false);
  }
}

function confirmDeletion() {
  $("delete-description").textContent = `Заявка №${state.editingId} будет удалена. Это действие нельзя отменить.`;
  message("delete-message");
  $("confirm-delete").disabled = false;
  $("delete-dialog").showModal();
  $("delete-dialog").querySelector(".dialog-actions .secondary").focus();
}

async function deleteTicket() {
  if (state.deleteBusy || state.editingId === null) return;
  const session = state.session;
  state.deleteBusy = true;
  $("confirm-delete").disabled = true;
  message("delete-message");
  try {
    await api(`/tickets/${state.editingId}`, {method: "DELETE"});
    $("delete-dialog").close();
    $("ticket-dialog").close();
    toast("Заявка удалена");
    await loadTickets({force: true});
  } catch (error) {
    reportError("delete-message", error);
  } finally {
    if (session === state.session) {
      state.deleteBusy = false;
      $("confirm-delete").disabled = false;
    }
  }
}

function renderChatAvailability(error = "") {
  const availability = state.chatAvailability;
  const ready = availability === "ready";
  const empty = availability === "empty";
  const admin = state.user?.role === "admin";
  $("chat-empty").hidden = !ready || $("chat-history").childElementCount > 0;
  $("chat-form").hidden = !ready;
  $("chat-availability").hidden = availability === null || ready;
  $("chat-availability-actions").hidden = !empty && availability !== "error";
  $("chat-empty-action").hidden = !empty;
  if (empty) {
    $("chat-availability-title").textContent = "Пока нет доступных документов";
    $("chat-availability-message").textContent = admin
      ? "Загрузите документ в базу знаний и создайте индекс."
      : "Ассистент сможет отвечать после публикации проиндексированных документов. Пока можно создать заявку.";
    $("chat-empty-action").textContent = admin ? "Открыть базу знаний" : "Создать заявку";
  } else if (availability === "error") {
    $("chat-availability-title").textContent = "Не удалось проверить базу знаний";
    $("chat-availability-message").textContent = error;
  } else if (availability === "loading") {
    $("chat-availability-title").textContent = "Проверяем базу знаний…";
    $("chat-availability-message").textContent = "";
  }
}

async function loadChatAvailability() {
  if (!state.user || state.chatAvailability === "loading") return;
  state.chatAvailability = "loading";
  renderChatAvailability();
  try {
    const {has_indexed_documents: available} = await api("/chat/status");
    state.chatAvailability = available ? "ready" : "empty";
    renderChatAvailability();
  } catch (error) {
    if (error instanceof SessionChanged) return;
    state.chatAvailability = "error";
    renderChatAvailability(error.message);
  }
}

function addChatMessage(role, label, text) {
  const chatMessage = node("article", `chat-message ${role}`);
  chatMessage.append(node("strong", "", label), node("p", "", text));
  $("chat-empty").hidden = true;
  const history = $("chat-history");
  history.hidden = false;
  history.append(chatMessage);
  history.scrollTop = history.scrollHeight;
  return chatMessage;
}

async function askQuestion(event) {
  event.preventDefault();
  const question = $("chat-question").value.trim();
  if (state.chatBusy || state.chatAvailability !== "ready" || !question) return;
  const session = state.session;
  state.chatBusy = true;
  $("chat-send").disabled = true;
  $("chat-question").value = "";
  addChatMessage("question", "Вы", question);
  const pending = addChatMessage("answer", "AI-ассистент", "Ищем ответ в базе знаний…");
  try {
    const answer = await api("/chat/ask", {method: "POST", body: {question}});
    pending.querySelector("p").textContent = answer.answer;
    if (answer.sources.length) {
      const sources = node("div", "source-buttons");
      for (const source of answer.sources) {
        const text = source.page_number ? `${source.filename} · стр. ${source.page_number}` : source.filename;
        sources.append(button(text, "button secondary", () => void showSource(source)));
      }
      pending.append(sources);
    }
    if (!answer.has_answer) await loadChatAvailability();
  } catch (error) {
    if (!(error instanceof SessionChanged)) {
      pending.classList.add("error");
      pending.querySelector("p").textContent = error.message;
      if (!$("chat-question").value) $("chat-question").value = question;
    }
  } finally {
    if (session === state.session) {
      state.chatBusy = false;
      $("chat-send").disabled = false;
      const history = $("chat-history");
      history.scrollTop = history.scrollHeight;
    }
  }
}

async function showSource(source) {
  if (!Number.isInteger(source.document_id) || !Number.isInteger(source.chunk_id)) return;
  const sequence = ++state.sourceRequest;
  $("source-meta").textContent = source.filename;
  $("source-text").textContent = "Загружаем фрагмент…";
  $("source-dialog").showModal();
  try {
    const fragment = await api(`/documents/${source.document_id}/chunks/${source.chunk_id}`);
    if (sequence === state.sourceRequest && $("source-dialog").open) {
      $("source-meta").textContent = fragment.page_number ? `${fragment.filename} · страница ${fragment.page_number}` : fragment.filename;
      $("source-text").textContent = fragment.text;
    }
  } catch (error) {
    if (!(error instanceof SessionChanged) && sequence === state.sourceRequest && $("source-dialog").open) $("source-text").textContent = error.message;
  }
}

function formatBytes(bytes) {
  return bytes < 1024 ? `${bytes} Б` : `${Math.round(bytes / 1024)} КиБ`;
}

function renderDocuments() {
  const rows = document.createDocumentFragment();
  for (const document of state.documents) {
    const ready = document.chunk_count > 0 && document.indexed_chunks === document.chunk_count;
    const row = node("tr");
    const file = node("td");
    file.append(node("strong", "row-title", document.filename), node("span", "row-description", formatBytes(document.size_bytes)));
    const index = node("td", "", document.chunk_count ? `${document.indexed_chunks} из ${document.chunk_count}` : "Не создан");
    const visibility = node("td");
    visibility.append(badge(document.is_published ? "Опубликован" : "Черновик", document.is_published ? "closed" : ""));
    const actions = node("td");
    const actionButtons = node("div", "doc-actions");
    if (!ready) {
      const indexButton = button("Индексировать", "button secondary", () => void indexDocument(document));
      indexButton.disabled = state.documentBusy || state.documentLoading;
      actionButtons.append(indexButton);
    }
    if (ready || document.is_published) {
      const publish = button(document.is_published ? "Снять с публикации" : "Опубликовать", "button quiet", () => void changeVisibility(document));
      publish.disabled = state.documentBusy || state.documentLoading;
      actionButtons.append(publish);
    }
    actions.append(actionButtons);
    row.append(file, index, visibility, actions);
    rows.append(row);
  }
  $("document-rows").replaceChildren(rows);
  $("document-table").hidden = !state.documents.length;
  $("document-empty").hidden = !state.documentsLoaded || Boolean(state.documents.length);
  $("select-document").disabled = state.documentBusy || state.documentLoading;
  $("refresh-documents").disabled = state.documentBusy || state.documentLoading;
}

async function loadDocuments({quiet = false} = {}) {
  if (state.documentLoading || state.user?.role !== "admin") return;
  const session = state.session;
  state.documentLoading = true;
  renderDocuments();
  if (!quiet) message("document-message", "Загружаем документы…");
  try {
    state.documents = await api("/documents/");
    state.documentsLoaded = true;
    if (!quiet) message("document-message");
  } catch (error) {
    if (!quiet) reportError("document-message", error);
    else if (!(error instanceof SessionChanged)) state.documentsLoaded = false;
  } finally {
    if (session === state.session) {
      state.documentLoading = false;
      renderDocuments();
    }
  }
}

async function documentAction(action, success) {
  if (state.documentBusy || state.documentLoading) return;
  const session = state.session;
  state.documentBusy = true;
  renderDocuments();
  try {
    await action();
    message("document-message");
    toast(success);
  } catch (error) {
    reportError("document-message", error);
  } finally {
    if (session === state.session) {
      await loadDocuments({quiet: true});
      if (session === state.session) {
        state.documentBusy = false;
        renderDocuments();
      }
    }
  }
}

async function uploadDocument() {
  const file = $("document-file").files[0];
  $("document-file").value = "";
  if (!file) return;
  if (file.size > 5 * 1024 * 1024) {
    message("document-message", "Размер файла превышает 5 МиБ.", true);
    return;
  }
  await documentAction(async () => {
    message("document-message", `Загружаем ${file.name}…`);
    const body = new FormData();
    body.set("file", file);
    await api("/documents/", {method: "POST", body});
  }, "Документ загружен");
}

async function indexDocument(document) {
  await documentAction(async () => {
    const path = `/documents/${document.id}`;
    message("document-message", `Извлекаем текст из ${document.filename}…`);
    await api(`${path}/extract-text`, {method: "POST"});
    const {chunk_count: total} = await api(`${path}/chunks`, {method: "POST"});
    if (!total) throw new Error("В документе нет фрагментов для индексации.");
    let remaining = total;
    while (remaining > 0) {
      message("document-message", `Индексация ${document.filename} · ${total - remaining} из ${total}`);
      const batch = await api(`${path}/embeddings`, {method: "POST"});
      if (batch.remaining_chunks >= remaining) throw new Error("Индексация остановилась. Обновите список и попробуйте снова.");
      remaining = batch.remaining_chunks;
    }
  }, "Индекс документа готов");
}

async function changeVisibility(document) {
  await documentAction(async () => {
    message("document-message", "Обновляем видимость документа…");
    await api(`/documents/${document.id}/visibility`, {method: "PATCH", body: {is_published: !document.is_published}});
  }, document.is_published ? "Документ перенесён в черновики" : "Документ опубликован");
}

async function initialize() {
  addOptions("ticket-category", categories);
  addOptions("filter-category", categories);
  addOptions("ticket-priority", priorities);
  addOptions("filter-priority", priorities);
  addOptions("ticket-status", statuses);
  $("auth-form").addEventListener("submit", logIn);
  $("auth-switch").addEventListener("click", () => setAuthMode(state.authMode === "login" ? "register" : "login"));
  $("logout").addEventListener("click", () => showSignedOut());
  $("refresh-tickets").addEventListener("click", () => void loadTickets());
  $("create-ticket").addEventListener("click", () => openTicket());
  $("ticket-empty-action").addEventListener("click", () => {
    if (state.tickets.length === 0) openTicket();
    else { resetTicketFilters(); renderTickets(); }
  });
  for (const link of document.querySelectorAll("[data-view]")) link.addEventListener("click", () => showView(link.dataset.view));
  for (const card of document.querySelectorAll("[data-status]")) card.addEventListener("click", () => { state.ticketStatus = card.dataset.status; renderTickets(); });
  for (const id of ["ticket-search", "filter-category", "filter-priority"]) $(id).addEventListener("input", renderTickets);
  $("ticket-form").addEventListener("submit", saveTicket);
  $("classify-ticket").addEventListener("click", classifyTicket);
  $("delete-ticket").addEventListener("click", confirmDeletion);
  $("confirm-delete").addEventListener("click", deleteTicket);
  const blockedClose = (id) => (id === "ticket-dialog" && state.ticketBusy) || (id === "delete-dialog" && state.deleteBusy);
  for (const control of document.querySelectorAll("[data-close]")) {
    control.addEventListener("click", () => { if (!blockedClose(control.dataset.close)) $(control.dataset.close).close(); });
  }
  for (const dialog of document.querySelectorAll("dialog")) dialog.addEventListener("cancel", (event) => { if (blockedClose(dialog.id)) event.preventDefault(); });
  $("chat-form").addEventListener("submit", askQuestion);
  $("refresh-chat-status").addEventListener("click", () => void loadChatAvailability());
  $("chat-empty-action").addEventListener("click", () => {
    if (state.user?.role === "admin") showView("documents");
    else openTicket();
  });
  $("select-document").addEventListener("click", () => $("document-file").click());
  $("document-file").addEventListener("change", uploadDocument);
  $("refresh-documents").addEventListener("click", () => void loadDocuments());
  const token = storedToken();
  if (!token) return;
  putToken(token);
  setAuthBusy(true);
  try {
    showWorkspace(await api("/auth/me"));
  } catch (error) {
    if (!(error instanceof SessionChanged)) showSignedOut(error.message);
  } finally {
    setAuthBusy(false);
  }
}

void initialize();
