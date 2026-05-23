import "./mission-control.css";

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
    text: "Initiating profile analysis. What are your top skills? (e.g. Python, Leadership, UX Design, Data Analysis)",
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
    let last = 0; let m;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last) parts.push(line.slice(last, m.index));
      parts.push(<strong key={m.index}>{m[2]}</strong>);
      last = m.index + m[0].length;
    }
    parts.push(line.slice(last));
    return <span key={li}>{parts}{li < arr.length - 1 && <br />}</span>;
  });
}

export function MissionControl() {
  return (
    <div className="mc-root">
      <aside className="mc-sidebar">
        <div className="mc-logo">
          <div className="mc-logo-hex">
            <svg width="32" height="32" viewBox="0 0 32 32" fill="none">
              <path d="M16 2L29 9.5V22.5L16 30L3 22.5V9.5L16 2Z" stroke="#4B8BBE" strokeWidth="1.5" fill="rgba(75,139,190,0.1)"/>
              <path d="M16 8L23 12V20L16 24L9 20V12L16 8Z" fill="#4B8BBE" fillOpacity="0.3"/>
            </svg>
          </div>
          <div>
            <div className="mc-logo-name">PROJECT FORGE</div>
            <div className="mc-logo-tag">Future Occupation & Role Guidance</div>
          </div>
        </div>

        <button className="mc-new-btn">
          <span>+</span>
          <span>New Session</span>
        </button>

        <div className="mc-section-label">Recent Sessions</div>
        <div className="mc-sessions">
          {sessions.map((s) => (
            <div key={s.id} className={`mc-session ${s.active ? "mc-session-active" : ""}`}>
              <div className="mc-session-icon">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
                </svg>
              </div>
              <div className="mc-session-info">
                <div className="mc-session-title">{s.title}</div>
                <div className="mc-session-time">{s.time}</div>
              </div>
              {s.active && <div className="mc-active-pill">Active</div>}
            </div>
          ))}
        </div>

        <div className="mc-stats-panel">
          <div className="mc-stats-title">System Status</div>
          <div className="mc-stat-row">
            <span className="mc-stat-label">Profiles Loaded</span>
            <span className="mc-stat-value">1,300</span>
          </div>
          <div className="mc-stat-row">
            <span className="mc-stat-label">Career Paths</span>
            <span className="mc-stat-value">50</span>
          </div>
          <div className="mc-stat-row">
            <span className="mc-stat-label">ML Engine</span>
            <span className="mc-stat-online">● Online</span>
          </div>
          <div className="mc-stat-row">
            <span className="mc-stat-label">Match Accuracy</span>
            <span className="mc-stat-value">94.2%</span>
          </div>
        </div>
      </aside>

      <main className="mc-main">
        <header className="mc-header">
          <div className="mc-header-left">
            <div className="mc-breadcrumb">
              <span className="mc-breadcrumb-root">PROJECT FORGE</span>
              <span className="mc-breadcrumb-sep">›</span>
              <span className="mc-breadcrumb-current">Career Analysis · Session 001</span>
            </div>
            <div className="mc-progress-bar">
              <div className="mc-progress-fill" style={{ width: "40%" }} />
              <span className="mc-progress-label">Profile Collection · Step 2 of 4</span>
            </div>
          </div>
          <div className="mc-header-actions">
            <button className="mc-action-btn">☀</button>
            <button className="mc-primary-btn">+ New</button>
          </div>
        </header>

        <div className="mc-messages">
          {messages.map((m, i) => (
            <div key={i} className={`mc-msg ${m.role === "user" ? "mc-msg-user" : "mc-msg-bot"}`}>
              {m.role === "bot" && (
                <div className="mc-avatar mc-avatar-bot">
                  <svg width="16" height="16" viewBox="0 0 32 32" fill="none">
                    <path d="M16 2L29 9.5V22.5L16 30L3 22.5V9.5L16 2Z" stroke="#4B8BBE" strokeWidth="2" fill="rgba(75,139,190,0.2)"/>
                  </svg>
                </div>
              )}
              <div className={`mc-bubble ${m.role === "user" ? "mc-bubble-user" : "mc-bubble-bot"}`}>
                {renderMd(m.text)}
              </div>
              {m.role === "user" && (
                <div className="mc-avatar mc-avatar-user">U</div>
              )}
            </div>
          ))}
          <div className="mc-msg mc-msg-bot">
            <div className="mc-avatar mc-avatar-bot">
              <svg width="16" height="16" viewBox="0 0 32 32" fill="none">
                <path d="M16 2L29 9.5V22.5L16 30L3 22.5V9.5L16 2Z" stroke="#4B8BBE" strokeWidth="2" fill="rgba(75,139,190,0.2)"/>
              </svg>
            </div>
            <div className="mc-bubble mc-bubble-bot mc-typing">
              <span /><span /><span />
            </div>
          </div>
        </div>

        <div className="mc-input-row">
          <input className="mc-input" placeholder="Type your response…" />
          <button className="mc-send">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="22" y1="2" x2="11" y2="13"/>
              <polygon points="22 2 15 22 11 13 2 9 22 2"/>
            </svg>
          </button>
        </div>
      </main>
    </div>
  );
}
