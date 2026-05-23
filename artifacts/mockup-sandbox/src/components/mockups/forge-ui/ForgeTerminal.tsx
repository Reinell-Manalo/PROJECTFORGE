import "./forge-terminal.css";

const sessions = [
  { id: "1", title: "Software Engineering", time: "2m ago", active: true },
  { id: "2", title: "Data Science Path", time: "1h ago", active: false },
  { id: "3", title: "Product Management", time: "Yesterday", active: false },
];

const messages = [
  {
    role: "bot",
    text: "Hello! I'm **PROJECT FORGE** — your Future Occupation & Role Guidance Engine.\n\nI match your profile against **1,300 real career profiles** across 50 career paths.\n\n**A)** Discover which careers best match your profile\n**B)** Explore requirements for a specific career",
  },
  { role: "user", text: "A" },
  {
    role: "bot",
    text: "Initiating profile analysis… What are your top skills? List a few like: Python, Leadership, UX Design, Data Analysis.",
  },
  { role: "user", text: "Python, machine learning, data visualization" },
  {
    role: "bot",
    text: "Strong technical stack detected. What fields or domains interest you most? (e.g. Healthcare, Finance, AI Research, Sustainability)",
  },
];

function renderMd(text: string) {
  return text.split("\n").map((line, li, arr) => {
    const parts: React.ReactNode[] = [];
    const re = /(\*\*(.+?)\*\*)/g;
    let last = 0;
    let m;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last) parts.push(line.slice(last, m.index));
      parts.push(<strong key={m.index}>{m[2]}</strong>);
      last = m.index + m[0].length;
    }
    parts.push(line.slice(last));
    return (
      <span key={li}>
        {parts}
        {li < arr.length - 1 && <br />}
      </span>
    );
  });
}

export function ForgeTerminal() {
  return (
    <div className="ft-root">
      {/* Sidebar */}
      <aside className="ft-sidebar">
        <div className="ft-logo">
          <span className="ft-logo-icon">⬡</span>
          <div>
            <div className="ft-logo-name">PROJECT FORGE</div>
            <div className="ft-logo-sub">CAREER INTELLIGENCE ENGINE</div>
          </div>
        </div>

        <button className="ft-new-btn">
          <span className="ft-new-icon">+</span>
          <span>New Session</span>
        </button>

        <div className="ft-session-list">
          <div className="ft-section-label">// RECENT SESSIONS</div>
          {sessions.map((s) => (
            <div key={s.id} className={`ft-session ${s.active ? "ft-session-active" : ""}`}>
              <div className="ft-session-dot" />
              <div className="ft-session-content">
                <div className="ft-session-title">{s.title}</div>
                <div className="ft-session-time">{s.time}</div>
              </div>
            </div>
          ))}
        </div>

        <div className="ft-sidebar-footer">
          <div className="ft-stat">
            <span className="ft-stat-val">1,300</span>
            <span className="ft-stat-lbl">Profiles</span>
          </div>
          <div className="ft-stat-divider" />
          <div className="ft-stat">
            <span className="ft-stat-val">50</span>
            <span className="ft-stat-lbl">Careers</span>
          </div>
          <div className="ft-stat-divider" />
          <div className="ft-stat">
            <span className="ft-stat-val">
              <span className="ft-online-dot" />
              LIVE
            </span>
            <span className="ft-stat-lbl">Status</span>
          </div>
        </div>
      </aside>

      {/* Main */}
      <main className="ft-main">
        {/* Header */}
        <header className="ft-header">
          <div className="ft-header-left">
            <span className="ft-header-bracket">[</span>
            <span className="ft-header-title">FORGE</span>
            <span className="ft-header-bracket">]</span>
            <span className="ft-header-sep">::</span>
            <span className="ft-header-session">session_001 · profile_analysis</span>
          </div>
          <div className="ft-header-right">
            <button className="ft-icon-btn" title="Light mode">☀</button>
            <button className="ft-icon-btn ft-icon-active">⊞ New</button>
          </div>
        </header>

        {/* Messages */}
        <div className="ft-messages">
          {messages.map((m, i) => (
            <div key={i} className={`ft-msg ${m.role === "user" ? "ft-msg-user" : "ft-msg-bot"}`}>
              {m.role === "bot" && (
                <div className="ft-avatar ft-avatar-bot">
                  <span>⬡</span>
                </div>
              )}
              <div className={`ft-bubble ${m.role === "user" ? "ft-bubble-user" : "ft-bubble-bot"}`}>
                {renderMd(m.text)}
              </div>
              {m.role === "user" && (
                <div className="ft-avatar ft-avatar-user">YOU</div>
              )}
            </div>
          ))}

          {/* Typing */}
          <div className="ft-msg ft-msg-bot">
            <div className="ft-avatar ft-avatar-bot"><span>⬡</span></div>
            <div className="ft-bubble ft-bubble-bot ft-typing">
              <span className="ft-dot" />
              <span className="ft-dot" />
              <span className="ft-dot" />
            </div>
          </div>
        </div>

        {/* Input */}
        <div className="ft-input-area">
          <div className="ft-prompt-prefix">&gt;_</div>
          <input className="ft-input" placeholder="Enter your response..." />
          <button className="ft-send-btn">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="22" y1="2" x2="11" y2="13" />
              <polygon points="22 2 15 22 11 13 2 9 22 2" />
            </svg>
          </button>
        </div>
      </main>
    </div>
  );
}
