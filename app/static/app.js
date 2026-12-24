const views = document.querySelectorAll(".view");
const navs = document.querySelectorAll(".nav");
const dialog = document.getElementById("detail-dialog");
let currentUser = null;
let teams = [];

async function request(url, options = {}) {
  const headers = {...(options.headers || {})};
  const requestOptions = {...options, headers};
  if (options.body && typeof options.body !== "string") {
    headers["Content-Type"] = "application/json";
    requestOptions.body = JSON.stringify(options.body);
  }
  const response = await fetch(url, requestOptions);
  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    throw new Error(data.detail || `İstek başarısız oldu (${response.status}).`);
  }
  return data;
}

function showError(message) {
  window.alert(message);
}

async function initialize() {
  try {
    const state = await request("/api/session");
    if (state.user) {
      showApplication(state.user);
    } else {
      document.getElementById("auth-view").hidden = false;
      document.getElementById("setup-panel").hidden = !state.setup_required;
      document.getElementById("login-panel").hidden = state.setup_required;
    }
  } catch (error) {
    document.getElementById("login-panel").hidden = false;
    document.getElementById("auth-error").textContent = error.message;
  }
}

document.getElementById("setup-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const payload = Object.fromEntries(new FormData(form));
  try {
    const data = await request("/api/setup", {method: "POST", body: payload});
    form.reset();
    showApplication(data.user);
  } catch (error) {
    document.getElementById("auth-error").textContent = error.message;
    document.getElementById("setup-panel").insertAdjacentHTML(
      "beforeend", `<p class="error-message" role="alert">${escapeHtml(error.message)}</p>`
    );
  }
});

document.getElementById("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const payload = Object.fromEntries(new FormData(form));
  try {
    const data = await request("/api/login", {method: "POST", body: payload});
    form.reset();
    document.getElementById("auth-error").textContent = "";
    showApplication(data.user);
  } catch (error) {
    document.getElementById("auth-error").textContent = error.message;
  }
});

document.getElementById("logout-button").addEventListener("click", async () => {
  try {
    await request("/api/logout", {method: "POST"});
    currentUser = null;
    document.getElementById("app-layout").hidden = true;
    document.getElementById("current-user").hidden = true;
    document.getElementById("logout-button").hidden = true;
    document.getElementById("auth-view").hidden = false;
    document.getElementById("login-panel").hidden = false;
  } catch (error) {
    showError(error.message);
  }
});

function showApplication(user) {
  currentUser = user;
  document.getElementById("auth-view").hidden = true;
  document.getElementById("app-layout").hidden = false;
  const userLabel = document.getElementById("current-user");
  userLabel.textContent = `${user.full_name} · ${roleName(user.role)}`;
  userLabel.hidden = false;
  document.getElementById("logout-button").hidden = false;
  document.querySelectorAll("[data-role]").forEach((item) => {
    const allowed = item.dataset.role.split(",").some((role) => (
      user.role === role || user.role === "admin"
    ));
    item.hidden = !allowed;
  });
  loadView("new");
}

function loadView(name) {
  navs.forEach((item) => item.classList.toggle("active", item.dataset.view === name));
  views.forEach((view) => view.classList.toggle("active", view.id === `${name}-view`));
  const loaders = {
    tickets: loadTickets,
    approvals: loadApprovals,
    dashboard: loadDashboard,
    evaluation: loadEvaluation,
    users: loadUsers,
  };
  if (loaders[name]) loaders[name]().catch((error) => showError(error.message));
}

navs.forEach((nav) => nav.addEventListener("click", () => loadView(nav.dataset.view)));
document.getElementById("close-dialog").addEventListener("click", () => dialog.close());
document.getElementById("refresh-tickets").addEventListener("click", () => {
  loadTickets().catch((error) => showError(error.message));
});
document.getElementById("run-evaluation").addEventListener("click", () => {
  runEvaluation().catch((error) => {
    document.getElementById("evaluation-status").textContent = error.message;
  });
});

document.getElementById("ticket-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const payload = Object.fromEntries(new FormData(form));
  try {
    const data = await request("/api/tickets", {method: "POST", body: payload});
    form.reset();
    await renderTicketDetail(data.ticket);
  } catch (error) {
    showError(error.message);
  }
});

async function loadTickets() {
  const data = await request("/api/tickets");
  const container = document.getElementById("ticket-list");
  if (!data.tickets.length) {
    container.innerHTML = "<p class='small'>Henüz kayıt bulunmuyor.</p>";
    return;
  }
  container.innerHTML = data.tickets.map(ticketCard).join("");
  container.querySelectorAll("[data-ticket]").forEach((card) => {
    card.addEventListener("click", () => {
      openTicket(Number(card.dataset.ticket)).catch((error) => showError(error.message));
    });
  });
}

async function loadApprovals() {
  const data = await request("/api/tickets?status=Onay%20Bekliyor");
  const container = document.getElementById("approval-list");
  if (!data.tickets.length) {
    container.innerHTML = "<p class='small'>Bekleyen insan onayı bulunmuyor.</p>";
    return;
  }
  container.innerHTML = data.tickets.map(ticketCard).join("");
  container.querySelectorAll("[data-ticket]").forEach((card) => {
    card.addEventListener("click", () => {
      openTicket(Number(card.dataset.ticket)).catch((error) => showError(error.message));
    });
  });
}

async function loadDashboard() {
  const data = await request("/api/dashboard");
  document.getElementById("stats").innerHTML = `
    <div class="stat"><strong>${data.total}</strong>Toplam kayıt</div>
    <div class="stat"><strong>${data.open}</strong>Açık kayıt</div>
    <div class="stat"><strong>${data.waiting_approvals}</strong>Onay bekleyen</div>
    <div class="stat"><strong>${data.overdue_sla}</strong>SLA uyarısı</div>
    <div class="stat"><strong>${data.average_resolution_hours}</strong>Ortalama çözüm saati</div>
    <div class="stat"><strong>${data.reassignments}</strong>Yeniden atama</div>
    <div class="stat"><strong>${data.human_corrections}</strong>İnsan düzeltmesi</div>
    <div class="stat"><strong>${data.average_rating ?? "-"}</strong>Ortalama değerlendirme (${data.rating_count})</div>
  `;
  const weekly = data.weekly_report;
  document.getElementById("category-stats").innerHTML = `
    <h3>Kategori dağılımı</h3>
    ${data.categories.map((item) => (
      `<p>${escapeHtml(turkishCategory(item.name))}: ${item.count}</p>`
    )).join("")}
    <h3>Son ${weekly.period_days} gün</h3>
    <p>Açılan: ${weekly.opened} · Çözülen: ${weekly.resolved} · SLA içinde: ${weekly.resolved_within_sla} · SLA aşıldı: ${weekly.resolved_after_sla} · Açık ve gecikmiş: ${weekly.open_overdue}</p>
    <p>Tekrarlayan başlıklar: ${weekly.recurring_issues.length
      ? weekly.recurring_issues.map((item) => `${escapeHtml(item.title)} (${item.count})`).join(" · ")
      : "yok"}</p>
  `;
}

async function loadEvaluation() {
  const data = await request("/api/evaluation");
  const evaluation = data.evaluation;
  const names = {
    keyword_rules: "Kural tabanlı",
    tfidf_logistic_regression: "TF-IDF + lojistik regresyon",
    hybrid_keyword_candidate: "TF-IDF + sınırlı Türkçe anahtar kelime (aday)",
    llm_only: "Yalnızca LLM",
    classic_rag: "Klasik RAG",
    agentic_rag: "Ajanlı RAG",
  };
  const renderComparison = (title, items) => `
    <div class="dialog-section">
      <h3>${title}</h3>
      <table class="comparison-table">
        <thead><tr><th>Yöntem</th><th>Doğruluk</th><th>Makro F1</th><th>Görev başarısı</th><th>Örnek</th><th>Durum</th></tr></thead>
        <tbody>
          ${Object.entries(items).map(([name, result]) => `
            <tr>
              <td>${names[name] || escapeHtml(name)}</td>
              <td>${formatMetric(result.accuracy)}</td>
              <td>${formatMetric(result.macro_f1)}</td>
              <td>${formatMetric(result.task_success_rate)}</td>
              <td>${result.sample_count ?? "-"}</td>
              <td>${escapeHtml(result.status || "Ölçüldü")}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
  const metrics = evaluation.classification;
  const criticReasons = evaluation.rag.critic_failure_reasons || {};
  const agenticSteps = evaluation.rag.agentic_steps || {};
  const turkishRag = evaluation.turkish_evaluation.llm_benchmark?.rag;
  const turkishCriticReasons = turkishRag?.critic_failure_reasons || {};
  const turkishAgenticSteps = turkishRag?.agentic_steps || {};
  const renderCriticReasons = (reasons) => Object.keys(reasons).length
    ? `<ul>${Object.entries(reasons).map(([reason, count]) => `<li>${escapeHtml(reason)}: ${count}</li>`).join("")}</ul>`
    : "<p>Henüz LLM kıyaslaması çalıştırılmadı.</p>";
  document.getElementById("evaluation-content").innerHTML = `
    <div class="stats">
      <div class="stat"><strong>${formatMetric(metrics.accuracy)}</strong>Doğruluk</div>
      <div class="stat"><strong>${formatMetric(metrics.macro_f1)}</strong>Makro F1</div>
      <div class="stat"><strong>${formatMetric(evaluation.routing.top1_accuracy)}</strong>Top-1 ekip</div>
      <div class="stat"><strong>${formatMetric(evaluation.routing.top3_accuracy)}</strong>Top-3 ekip</div>
    </div>
    <p>Üretimde TF-IDF sınıflandırıcısı kullanılır; anahtar kelime ağırlıklı aday,
      aynı örneklerde TF-IDF'ten iyi olduğu ölçülene kadar etkinleştirilmez.</p>
    <p>657 kayıtlık tam test bölümünde TF-IDF doğruluğu: ${formatMetric(evaluation.classification_test.tfidf_logistic_regression.accuracy)} ·
      ağırlıklı aday: ${formatMetric(evaluation.classification_test.hybrid.accuracy)}.</p>
    ${renderComparison(
      "Sınıflandırıcı seçimi — aynı 100 kayıt",
      evaluation.common_test_sample.classifier_candidate_comparison,
    )}
    <p class="small">LLM karşılaştırma durumu: ${escapeHtml(evaluation.llm_benchmark.status)} ·
      model: ${escapeHtml(evaluation.llm_benchmark.model || "-")} ·
      ortak örnek: ${evaluation.llm_benchmark.sample_count}</p>
    ${renderComparison("Aynı test alt kümesindeki yöntemler", evaluation.baseline_comparison)}
    <div class="dialog-section">
      <h3>Türkçe test kümesi (${evaluation.turkish_evaluation.sample_count} kayıt)</h3>
      <p>Kategori dağılımı: ${Object.entries(evaluation.turkish_evaluation.per_category_counts)
        .map(([category, count]) => `${escapeHtml(turkishCategory(category))}: ${count}`)
        .join(" · ")}</p>
      <p>Türkçe ağırlıklı aday doğruluğu (etkin değil): ${formatMetric(evaluation.turkish_evaluation.hybrid.accuracy)}
        (95% GA ${formatMetric(evaluation.turkish_evaluation.hybrid.accuracy_ci95.lower)}–${formatMetric(evaluation.turkish_evaluation.hybrid.accuracy_ci95.upper)})</p>
      <p>TF-IDF doğruluğu: ${formatMetric(evaluation.turkish_evaluation.tfidf_logistic_regression.accuracy)}
        · Belge düzeyinde RAG isabeti: ${formatMetric(evaluation.turkish_evaluation.document_retrieval.hit_rate)}
        (${evaluation.turkish_evaluation.document_retrieval.hits}/${evaluation.turkish_evaluation.document_retrieval.sample_count}; 95% GA
        ${formatMetric(evaluation.turkish_evaluation.document_retrieval.hit_rate_ci95.lower)}–${formatMetric(evaluation.turkish_evaluation.document_retrieval.hit_rate_ci95.upper)})</p>
      <p>Türkçe beş yöntem karşılaştırması: ${escapeHtml(evaluation.turkish_evaluation.llm_benchmark?.status || "Henüz çalıştırılmadı")}
        · örnek: ${evaluation.turkish_evaluation.llm_benchmark?.sample_count || 0}</p>
      ${renderComparison("Türkçe kümede aynı örnekler", evaluation.turkish_evaluation.baseline_comparison)}
      <h4>Türkçe Agentic RAG ölçümleri</h4>
      <p>Belge düzeyinde isabet: ${formatMetric(turkishRag?.retrieval_hit_rate)} ·
        atıf doğruluğu: ${formatMetric(turkishRag?.citation_accuracy)} ·
        Critic geçişi: ${formatMetric(turkishRag?.critic_pass_rate)} ·
        doğru çekimserlik: ${formatMetric(turkishRag?.abstention_accuracy)}</p>
      <h4>Türkçe Agentic RAG Critic başarısızlık nedenleri</h4>
      ${renderCriticReasons(turkishCriticReasons)}
      <p>Ajan adımları: yeniden arama ${turkishAgenticSteps.retrieval_retry_attempts ?? 0}
        (Critic iyileşmesi ${turkishAgenticSteps.retrieval_retry_critic_improvements ?? 0}) ·
        takip sorusu ${turkishAgenticSteps.follow_up_questions ?? 0} ·
        örnek araç çağrısı ${turkishAgenticSteps.mock_tool_executions ?? 0}/${turkishAgenticSteps.tool_requests ?? 0}</p>
    </div>
    <div class="dialog-section">
      <h3>Çok dilli benchmark RAG ve iş akışı ölçütleri</h3>
      <p>Bilgi tabanı Türkçe olduğu için bu kümedeki RAG sonuçları dil eşleşmesi kısıtı taşır; belge isabeti Türkçe kümede ayrıca gösterilir.</p>
      <p>Çok dilli kümede belge düzeyinde isabet ölçülmedi (soru başına altın belge etiketi yok).</p>
      <p>Atıf doğruluğu: ${formatMetric(evaluation.rag.citation_accuracy)}</p>
      <p>Kaynağa dayalı yanıt oranı: ${formatMetric(evaluation.rag.critic_pass_rate)}</p>
      <p>Kanıtsız soruda çekimserlik: ${formatMetric(evaluation.rag.abstention_accuracy)}</p>
      <p>İnsan onayı kural doğruluğu: ${formatMetric(evaluation.workflow.approval_rule_accuracy)}</p>
      <p>İnsan tarafından düzeltilen kararlar: ${evaluation.workflow.human_corrections}</p>
      <p>Ortalama model gecikmesi: ${evaluation.operations.average_latency_ms ?? "-"} ms</p>
      <p>Toplam girdi / çıktı tokenı: ${evaluation.operations.prompt_tokens ?? 0} / ${evaluation.operations.completion_tokens ?? 0}</p>
      <p>Yerel model API maliyeti: ${evaluation.operations.api_cost ?? "0"} (yerel çalıştırma)</p>
      <h4>Agentic RAG Critic başarısızlık nedenleri</h4>
      ${renderCriticReasons(criticReasons)}
      <p>Ajan adımları: yeniden arama ${agenticSteps.retrieval_retry_attempts ?? 0}
        (Critic iyileşmesi ${agenticSteps.retrieval_retry_critic_improvements ?? 0}) ·
        takip sorusu ${agenticSteps.follow_up_questions ?? 0} ·
        örnek araç çağrısı ${agenticSteps.mock_tool_executions ?? 0}/${agenticSteps.tool_requests ?? 0}</p>
    </div>
    <p class="small">${escapeHtml(evaluation.limitations.join(" "))}</p>
  `;
  document.getElementById("evaluation-status").textContent =
    evaluation.llm_status?.available
      ? `Yerel model hazır: ${evaluation.llm_status.model}`
      : `Yerel model kullanılamıyor: ${evaluation.llm_status?.error || "Modeli kontrol edin."}`;
}

async function runEvaluation() {
  const button = document.getElementById("run-evaluation");
  const status = document.getElementById("evaluation-status");
  const sampleSize = Number(document.getElementById("evaluation-sample-size").value);
  if (!Number.isInteger(sampleSize) || sampleSize < 100 || sampleSize > 102) {
    throw new Error("İki veri kümesini birlikte karşılaştırırken örnek sayısı 100 ile 102 arasında olmalıdır.");
  }
  button.disabled = true;
  status.textContent =
    `Çok dilli ve Türkçe kümeler çalışıyor (her biri en az 100, en çok ${sampleSize} kayıt); süre model hızına bağlıdır.`;
  try {
    await request("/api/evaluation/run", {
      method: "POST",
      body: {sample_size: sampleSize, seed: 42},
    });
    await loadEvaluation();
    status.textContent = "Karşılaştırma tamamlandı ve sonuçlar kaydedildi.";
  } finally {
    button.disabled = false;
  }
}

async function loadTeams() {
  const data = await request("/api/teams");
  teams = data.teams;
  document.getElementById("user-team").innerHTML = teams.map((team) => (
    `<option value="${team.id}">${escapeHtml(turkishTeam(team.name))}</option>`
  )).join("");
}

async function loadUsers() {
  await loadTeams();
  const data = await request("/api/users");
  document.getElementById("user-list").innerHTML = data.users.map((user) => `
    <div class="user-row">
      <strong>${escapeHtml(user.full_name)}</strong>
      <span>${escapeHtml(user.username)} · ${roleName(user.role)}</span>
      <span>${escapeHtml(turkishTeam(user.team || "Ekip atanmamış"))}</span>
    </div>
  `).join("");
}

document.getElementById("user-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const payload = Object.fromEntries(new FormData(form));
  if (payload.role === "technician") {
    payload.team_id = Number(payload.team_id);
  } else {
    payload.team_id = null;
  }
  try {
    await request("/api/users", {method: "POST", body: payload});
    form.reset();
    await loadUsers();
  } catch (error) {
    showError(error.message);
  }
});

async function openTicket(id) {
  const data = await request(`/api/tickets/${id}`);
  await renderTicketDetail(data.ticket);
}

async function renderTicketDetail(ticket) {
  document.getElementById("dialog-title").textContent = `#${ticket.id} - ${ticket.title}`;
  const sourceHtml = (ticket.sources || []).map((source) => `
    <div class="source">
      <strong>${escapeHtml(source.title)}</strong>
      <div class="small">${escapeHtml(source.id)} · benzerlik ${source.score}</div>
      <p>${escapeHtml(source.content)}</p>
    </div>
  `).join("");
  const comments = (ticket.comments || []).map((item) => `
    <div class="comment">
      <strong>${escapeHtml(item.full_name)}</strong> · ${roleName(item.role)}
      <p>${escapeHtml(item.body)}</p>
      <span class="small">${escapeHtml(item.created_at)}</span>
    </div>
  `).join("");
  const notifications = (ticket.notifications || []).map((item) => `
    <p class="notification">${escapeHtml(item.message)} · ${escapeHtml(turkishNotificationStatus(item.status))}</p>
  `).join("");
  const canApprove = ["approver", "admin"].includes(currentUser.role)
    && ticket.status === "Onay Bekliyor";
  const canAssign = ["technician", "admin"].includes(currentUser.role)
    && ticket.status !== "Onay Bekliyor"
    && !["Çözüldü", "Reddedildi"].includes(ticket.status);
  const canResolve = ["technician", "admin"].includes(currentUser.role)
    && ticket.assigned_to_id === currentUser.id
    && ["Atandı", "Inceleniyor"].includes(ticket.status);
  const canFeedback = currentUser.role === "employee"
    && ticket.requester_id === currentUser.id
    && ticket.status === "Çözüldü";
  const teamData = canAssign || canFeedback
    ? await request("/api/teams")
    : {teams: []};
  const techData = canAssign ? await request("/api/users/technicians") : {technicians: []};
  const availableTechnicians = techData.technicians.filter((tech) => (
    teamsForUser(tech, teamData.teams)
  ));
  const initialTeam = teamData.teams.find(
    (team) => team.name === (ticket.assigned_team || ticket.team)
  );
  const initialTeamId = initialTeam?.id;
  const initialTechnicians = availableTechnicians.filter(
    (tech) => tech.team_id === initialTeamId
  );
  document.getElementById("dialog-body").innerHTML = `
    <div class="badges">
      <span class="badge">${escapeHtml(turkishCategory(ticket.category))}</span>
      <span class="badge">${escapeHtml(turkishPriority(ticket.priority))}</span>
      <span class="badge">${escapeHtml(turkishStatus(ticket.status))}</span>
      <span class="badge">Güven: ${ticket.confidence ?? "-"}</span>
    </div>
    <div class="dialog-section">
      <h4>Talep ve analiz</h4>
      <p><strong>Talep sahibi:</strong> ${escapeHtml(ticket.requester_name || "-")}</p>
      <p>${escapeHtml(ticket.description)}</p>
      <p><strong>Önerilen ekip:</strong> ${escapeHtml(turkishTeam(ticket.team))}</p>
      <p><strong>Atanan ekip/teknisyen:</strong> ${escapeHtml(turkishTeam(ticket.assigned_team || "-"))} · ${escapeHtml(ticket.assignee_name || "-")}</p>
      <p><strong>SLA son zamanı:</strong> ${escapeHtml(ticket.sla_due_at || "-")}</p>
      <p><strong>Yanıt:</strong> ${escapeHtml(ticket.solution || "Henüz yanıt yok.")}</p>
      ${ticket.follow_up_question ? `<p><strong>Eksik bilgi için takip sorusu:</strong> ${escapeHtml(ticket.follow_up_question)}</p>` : ""}
      <p><strong>Kaynak denetimi:</strong> ${escapeHtml(turkishLlmStatus(ticket.llm_status))}</p>
    </div>
    <div class="dialog-section">
      <h4>Kaynaklar</h4>
      ${sourceHtml || "<p class='small'>İlgili kaynak bulunamadı.</p>"}
    </div>
    ${canApprove ? `
      <div class="dialog-section">
        <h4>İnsan onayı</h4>
        <label>Not<textarea id="approval-comment" rows="2"></textarea></label>
        <div class="approval-actions">
          <button class="primary" data-approval="Onaylandi">Onayla</button>
          <button class="danger-button" data-approval="Reddedildi">Reddet</button>
        </div>
      </div>
    ` : ""}
    ${canAssign ? `
      <form id="assignment-form" class="dialog-section assignment-form">
        <h4>Ekip ve teknisyen ataması</h4>
        <label>Ekip<select name="team_id" id="assignment-team">
          ${teamData.teams.map((team) => `<option value="${team.id}" ${team.id === initialTeamId ? "selected" : ""}>${escapeHtml(turkishTeam(team.name))}</option>`).join("")}
        </select></label>
        <label>Teknisyen<select name="technician_id">
          ${initialTechnicians.map((tech) => `<option value="${tech.id}">${escapeHtml(tech.full_name)} · ${escapeHtml(tech.username)}</option>`).join("")}
        </select></label>
        <button class="secondary" type="submit">Atamayı kaydet</button>
      </form>
    ` : ""}
    ${canResolve ? `
      <div class="dialog-section">
        <h4>Çözümü kaydet</h4>
        <label>Çözüm açıklaması<textarea id="resolution" rows="3"></textarea></label>
        <button id="resolve-ticket" class="secondary" type="button">Kaydı çözüldü olarak işaretle</button>
      </div>
    ` : ""}
    <div class="dialog-section">
      <h4>Yorumlar</h4>
      ${comments || "<p class='small'>Henüz yorum yok.</p>"}
      <form id="comment-form" class="form-grid">
        <label>Yorum<textarea name="body" rows="2" maxlength="2000" required></textarea></label>
        <button class="secondary" type="submit">Yorum ekle</button>
      </form>
    </div>
    ${canFeedback ? `
      <form id="feedback-form" class="dialog-section feedback-form">
        <h4>Çözüm değerlendirmesi</h4>
        <label>Puan<select name="rating"><option value="5">5 - Çok iyi</option><option value="4">4</option><option value="3">3</option><option value="2">2</option><option value="1">1 - Kötü</option></select></label>
        <label>Doğru kategori<select name="corrected_category">
          <option value="">Değişiklik yok</option>
          ${Object.entries(categoryNames()).map(([value, name]) => `<option value="${value}">${name}</option>`).join("")}
        </select></label>
        <label>Doğru ekip<select name="corrected_team">
          <option value="">Değişiklik yok</option>
          ${teamData.teams.map((team) => `<option value="${escapeHtml(team.name)}">${escapeHtml(turkishTeam(team.name))}</option>`).join("")}
        </select></label>
        <label>Yorum<textarea name="comment" rows="2" maxlength="1000"></textarea></label>
        <button class="primary" type="submit">Değerlendirmeyi kaydet</button>
      </form>
    ` : ""}
    <div class="dialog-section">
      <h4>Bildirim geçmişi</h4>
      ${notifications || "<p class='small'>Bildirim bulunmuyor.</p>"}
    </div>
  `;
  dialog.showModal();
  document.querySelectorAll("[data-approval]").forEach((button) => {
    button.addEventListener("click", () => {
      decideApproval(ticket.id, button.dataset.approval).catch((error) => showError(error.message));
    });
  });
  const assignmentForm = document.getElementById("assignment-form");
  if (assignmentForm) {
    assignmentForm.addEventListener("submit", (event) => {
      event.preventDefault();
      assignTicket(ticket.id, Object.fromEntries(new FormData(assignmentForm)))
        .catch((error) => showError(error.message));
    });
    document.getElementById("assignment-team").addEventListener("change", (event) => {
      const selectedTeam = Number(event.currentTarget.value);
      const selector = assignmentForm.elements.technician_id;
      const matching = availableTechnicians.filter((tech) => tech.team_id === selectedTeam);
      selector.innerHTML = matching.map((tech) => (
        `<option value="${tech.id}">${escapeHtml(tech.full_name)} · ${escapeHtml(tech.username)}</option>`
      )).join("");
      selector.disabled = matching.length === 0;
    });
  }
  const resolveButton = document.getElementById("resolve-ticket");
  if (resolveButton) {
    resolveButton.addEventListener("click", () => {
      resolveTicket(ticket.id).catch((error) => showError(error.message));
    });
  }
  document.getElementById("comment-form").addEventListener("submit", (event) => {
    event.preventDefault();
    addComment(ticket.id, Object.fromEntries(new FormData(event.currentTarget)))
      .catch((error) => showError(error.message));
  });
  const feedbackForm = document.getElementById("feedback-form");
  if (feedbackForm) {
    feedbackForm.addEventListener("submit", (event) => {
      event.preventDefault();
      const payload = Object.fromEntries(new FormData(feedbackForm));
      payload.rating = Number(payload.rating);
      payload.corrected_category = payload.corrected_category || null;
      payload.corrected_team = payload.corrected_team || null;
      submitFeedback(ticket.id, payload).catch((error) => showError(error.message));
    });
  }
}

function teamsForUser(technician, availableTeams) {
  return availableTeams.some((team) => team.id === technician.team_id);
}

async function decideApproval(ticketId, decision) {
  const comment = document.getElementById("approval-comment").value.trim();
  const data = await request(`/api/tickets/${ticketId}/approval`, {
    method: "POST",
    body: {decision, comment},
  });
  await renderTicketDetail(data.ticket);
  await loadApprovals();
}

async function assignTicket(ticketId, formData) {
  const data = await request(`/api/tickets/${ticketId}/assignment`, {
    method: "POST",
    body: {
      team_id: Number(formData.team_id),
      technician_id: Number(formData.technician_id),
    },
  });
  await renderTicketDetail(data.ticket);
  await loadTickets();
}

async function resolveTicket(ticketId) {
  const resolution = document.getElementById("resolution").value.trim();
  const data = await request(`/api/tickets/${ticketId}/resolve`, {
    method: "POST",
    body: {resolution},
  });
  await renderTicketDetail(data.ticket);
  await loadTickets();
}

async function addComment(ticketId, payload) {
  const data = await request(`/api/tickets/${ticketId}/comments`, {
    method: "POST", body: payload,
  });
  await renderTicketDetail(data.ticket);
}

async function submitFeedback(ticketId, payload) {
  const data = await request(`/api/tickets/${ticketId}/feedback`, {
    method: "POST", body: payload,
  });
  await renderTicketDetail(data.ticket);
  await loadTickets();
}

function ticketCard(ticket) {
  return `
    <article class="ticket-card ${ticket.status === "Onay Bekliyor" ? "approval" : ""}" data-ticket="${ticket.id}">
      <div>
        <strong>#${ticket.id} - ${escapeHtml(ticket.title)}</strong>
        <p>${escapeHtml(ticket.description).slice(0, 180)}</p>
        <div class="badges">
          <span class="badge">${escapeHtml(turkishCategory(ticket.category))}</span>
          <span class="badge">${escapeHtml(turkishPriority(ticket.priority))}</span>
          <span class="badge">${escapeHtml(turkishStatus(ticket.status))}</span>
        </div>
      </div>
      <span class="small">${escapeHtml(turkishTeam(ticket.assigned_team || ticket.team || "-"))}</span>
    </article>
  `;
}

function formatMetric(value) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "-";
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = String(value ?? "");
  return div.innerHTML;
}

function roleName(value) {
  return ({
    employee: "Çalışan",
    technician: "Teknisyen",
    approver: "Onaylayıcı",
    admin: "Yönetici",
  })[value] || value;
}

function categoryNames() {
  return {
    Donanim: "Donanım",
    Ag: "Ağ",
    Yazdirma: "Yazdırma",
    Erisim: "Erişim",
    Yazilim: "Yazılım",
    Diger: "Diğer",
  };
}

function turkishCategory(value) {
  return categoryNames()[value] || value || "-";
}

function turkishPriority(value) {
  return ({
    Dusuk: "Düşük",
    Orta: "Orta",
    Yuksek: "Yüksek",
    Kritik: "Kritik",
  })[value] || value || "-";
}

function turkishStatus(value) {
  return ({
    "Atama Taslağı": "Atama taslağı",
    Atandı: "Atandı",
    Inceleniyor: "İnceleniyor",
    "Onay Bekliyor": "Onay bekliyor",
    Reddedildi: "Reddedildi",
    "Çözüldü": "Çözüldü",
  })[value] || value || "-";
}

function turkishLlmStatus(value) {
  return ({
    complete: "Tamamlandı",
    unavailable: "Yerel model kullanılamıyor",
    abstained: "Yanıt üretilemedi",
    review_required: "İnsan incelemesi gerekli",
  })[value] || value || "-";
}

function turkishNotificationStatus(value) {
  return ({
    queued: "Kuyrukta",
    sent: "Gönderildi",
    failed: "Başarısız",
  })[value] || value || "-";
}

function turkishTeam(value) {
  return ({
    "Donanim Destek Ekibi": "Donanım Destek Ekibi",
    "Ag ve Altyapi Ekibi": "Ağ ve Altyapı Ekibi",
    "Cihaz ve Yazici Destegi": "Cihaz ve Yazıcı Destek Ekibi",
    "Kimlik ve Yetkilendirme Ekibi": "Kimlik ve Yetkilendirme Ekibi",
    "Kurumsal Yazilim Ekibi": "Kurumsal Yazılım Ekibi",
    "Genel Destek Ekibi": "Genel Destek Ekibi",
  })[value] || value || "-";
}

initialize();
