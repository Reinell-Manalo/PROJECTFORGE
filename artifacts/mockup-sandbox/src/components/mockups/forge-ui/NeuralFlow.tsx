import "./neural-flow.css";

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
    text: "Perfect. Let's build your profile. What are your strongest skills? For example: Python, Leadership, UX Design, Data Analysis.",
  },
  { role: "user", text: "Python, machine learning, data visualization" },
  {
    role: "bot",
    text: "Excellent foundation! Now, what fields excite you most? Think about domains like AI Research, Healthcare Tech, Finance, or Creative Industries.",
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

export function NeuralFlow() {
  return (
    <div className="nf-root">
      <aside className="nf-sidebar">
        <div className="nf-logo">
          <div className="nf-logo-mark">
            <div className="nf-logo-ring" />
            <div className="nf-logo-inner" />
          </div>
          <div>
            <div className="nf-logo-name">PROJECT FORGE</div>
            <div className="nf-logo-sub">Career Intelligence</div>
          </div>
        </div>

        <button className="nf-new-btn">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>
          </svg>
          New Session
        </button>

        <div className="nf-label">Conversations</div>
        <div className="nf-sessions">
          {sessions.map((s) => (
            <div key={s.id} className={`nf-session ${s.active ? "nf-session-active" : ""}`}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
              </svg>
              <div className="nf-session-info">
                <div className="nf-session-title">{s.title}</div>
                <div className="nf-session-time">{s.time}</div>
              </div>
            </div>
          ))}
        </div>

        <div className="nf-sidebar-bottom">
          <div className="nf-chip">
            <div className="nf-chip-dot" />
            1,300 profiles · 50 careers
          </div>
        </div>
      </aside>

      <main className="nf-main">
        <header className="nf-header">
          <div className="nf-header-title">
            <div className="nf-header-icon">
              <div className="nf-header-ring" />
              <div className="nf-header-inner-dot" />
            </div>
            <div>
              <div className="nf-header-name">PROJECT FORGE</div>
              <div className="nf-header-sub">Future Occupation & Role Guidance Engine</div>
            </div>
          </div>
          <div className="nf-header-actions">
            <button className="nf-hdr-btn">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/>
                <line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>
                <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/>
                <line x1="21" y1="12" x2="23" y2="12"/>
              </svg>
            </button>
            <button className="nf-new-hdr-btn">+ New</button>
          </div>
        </header>

        <div className="nf-step-tracker">
          {["Skills", "Interests", "Hobbies", "Results"].map((step, i) => (
            <div key={step} className={`nf-step ${i < 2 ? "nf-step-done" : i === 1 ? "nf-step-active" : ""}`}>
              <div className="nf-step-dot">
                {i < 1 ? (
                  <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                    <polyline points="20 6 9 17 4 12"/>
                  </svg>
                ) : (
                  <span>{i + 1}</span>
                )}
              </div>
              <span className="nf-step-label">{step}</span>
              {i < 3 && <div className={`nf-step-line ${i < 1 ? "nf-step-line-done" : ""}`} />}
            </div>
          ))}
        </div>

        <div className="nf-messages">
          {messages.map((m, i) => (
            <div key={i} className={`nf-msg ${m.role === "user" ? "nf-msg-user" : "nf-msg-bot"}`}>
              {m.role === "bot" && (
                <div className="nf-avatar nf-avatar-bot">
                  <div className="nf-av-ring" />
                  <div className="nf-av-dot" />
                </div>
              )}
              <div className={`nf-bubble ${m.role === "user" ? "nf-bubble-user" : "nf-bubble-bot"}`}>
                {renderMd(m.text)}
              </div>
              {m.role === "user" && (
                <div className="nf-avatar nf-avatar-user">U</div>
              )}
            </div>
          ))}
          <div className="nf-msg nf-msg-bot">
            <div className="nf-avatar nf-avatar-bot">
              <div className="nf-av-ring" /><div className="nf-av-dot" />
            </div>
            <div className="nf-bubble nf-bubble-bot nf-typing">
              <span /><span /><span />
            </div>
          </div>
        </div>

        <div className="nf-input-wrap">
          <input className="nf-input" placeholder="Share your thoughts…" />
          <button className="nf-send">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="22" y1="2" x2="11" y2="13"/>
              <polygon points="22 2 15 22 11 13 2 9 22 2"/>
            </svg>
          </button>
        </div>
      </main>
    </div>
  );
}
