import { useState, useRef, useEffect, useCallback, KeyboardEvent } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useSendChatMessage } from "@workspace/api-client-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import {
  Send, RefreshCw, Bot, User, Sparkles, Trophy,
  Plus, MessageSquare, Menu, X, Trash2, Sun, Moon,
  Zap, ChevronDown, ChevronUp,
} from "lucide-react";
import { CareerMatch, ChatMessageInputState, CollectedProfile } from "@workspace/api-client-react";
import {
  useChatSessions,
  generateSessionId,
  deriveTitle,
  ChatMessage,
  ChatSession,
} from "@/hooks/useChatSessions";

type EnrichedCareerMatch = CareerMatch & {
  common_skills?: string[];
  common_interests?: string[];
};

type DiscoveredCareer = {
  career: string;
  description: string;
  required_skills: string[];
  required_interests: string[];
  required_hobbies: string[];
  already_in_dataset?: boolean;
};

const EMPTY_COLLECTED: CollectedProfile = { skills: [], interests: [], hobbies: [] };

/* ── Theme hook ──────────────────────────────────────────────────────────────── */
function useTheme() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    if (typeof window === "undefined") return "light";
    return (localStorage.getItem("forge-theme") as "dark" | "light") ?? "light";
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    localStorage.setItem("forge-theme", theme);
  }, [theme]);

  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"));
  return { theme, toggleTheme };
}

/* ── Simple inline markdown renderer ────────────────────────────────────────── */
function renderMarkdown(text: string): React.ReactNode[] {
  const lines = text.split("\n");
  return lines.map((line, li) => {
    const parts: React.ReactNode[] = [];
    const regex = /(\*\*(.+?)\*\*|\*(.+?)\*)/g;
    let last = 0;
    let match: RegExpExecArray | null;
    while ((match = regex.exec(line)) !== null) {
      if (match.index > last) parts.push(line.slice(last, match.index));
      if (match[0].startsWith("**")) {
        parts.push(<strong key={`b-${li}-${match.index}`}>{match[2]}</strong>);
      } else {
        parts.push(<em key={`i-${li}-${match.index}`}>{match[3]}</em>);
      }
      last = match.index + match[0].length;
    }
    if (last < line.length) parts.push(line.slice(last));
    return (
      <span key={li}>
        {parts}
        {li < lines.length - 1 && <br />}
      </span>
    );
  });
}

/* ── Utilities ───────────────────────────────────────────────────────────────── */
function formatDate(iso: string) {
  const d = new Date(iso);
  const now = new Date();
  const diff = now.getTime() - d.getTime();
  if (diff < 60_000) return "Just now";
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)}m ago`;
  if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)}h ago`;
  if (diff < 604_800_000) return `${Math.floor(diff / 86_400_000)}d ago`;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/* ── Typing indicator ────────────────────────────────────────────────────────── */
function TypingIndicator() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="flex gap-3 max-w-[85%]"
    >
      <Avatar className="w-8 h-8 shadow-sm flex-shrink-0 border border-border/60">
        <AvatarFallback className="bg-white dark:bg-card text-primary">
          <Bot className="w-3.5 h-3.5" />
        </AvatarFallback>
      </Avatar>
      <div className="bg-white dark:bg-card border border-border/40 rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm flex items-center gap-1.5 h-[44px]">
        {[0, 0.18, 0.36].map((delay, i) => (
          <motion.div
            key={i}
            animate={{ y: [0, -4, 0], opacity: [0.4, 1, 0.4] }}
            transition={{ duration: 0.7, repeat: Infinity, delay, ease: "easeInOut" }}
            className="w-1.5 h-1.5 rounded-full bg-primary/50"
          />
        ))}
      </div>
    </motion.div>
  );
}

/* ── Sidebar ─────────────────────────────────────────────────────────────────── */
interface SidebarProps {
  sessions: ChatSession[];
  activeId: string;
  onNewChat: () => void;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onClose?: () => void;
}

function Sidebar({ sessions, activeId, onNewChat, onSelect, onDelete, onClose }: SidebarProps) {
  return (
    <div className="flex flex-col h-full sidebar-bg dark:bg-[#010e1f] border-r border-border/30 w-64 flex-shrink-0">

      {/* Logo */}
      <div className="flex items-center justify-between px-5 py-5 border-b border-border/20">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-lg flex items-center justify-center gradient-blue shadow-sm flex-shrink-0">
            <Sparkles className="w-3.5 h-3.5 text-white" />
          </div>
          <span className="forge-title font-black text-[10.5px] text-foreground tracking-widest truncate">
            PROJECT FORGE
          </span>
        </div>
        {onClose && (
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 text-muted-foreground hover:text-foreground"
            onClick={onClose}
          >
            <X className="w-3.5 h-3.5" />
          </Button>
        )}
      </div>

      {/* New Chat */}
      <div className="px-4 pt-4 pb-2">
        <button
          onClick={onNewChat}
          className="w-full flex items-center gap-2 px-3 py-2.5 rounded-xl gradient-blue text-white text-xs font-semibold shadow-md hover:opacity-90 active:opacity-80 transition-opacity"
        >
          <Plus className="w-3.5 h-3.5" />
          New Session
        </button>
      </div>

      {/* Sessions */}
      <div className="flex-1 overflow-y-auto px-3 py-2 space-y-0.5">
        {sessions.length === 0 && (
          <p className="text-[11px] text-muted-foreground text-center mt-10 px-4 leading-relaxed">
            Your sessions will appear here
          </p>
        )}
        {sessions.map((session) => {
          const isActive = session.id === activeId;
          const title = deriveTitle(session);
          const topCareer = session.predictions?.[0]?.career;
          return (
            <div
              key={session.id}
              className={`group relative flex items-start gap-2.5 px-3 py-2.5 rounded-xl cursor-pointer transition-all duration-150 ${
                isActive
                  ? "bg-primary/8 dark:bg-primary/15 shadow-sm"
                  : "hover:bg-black/4 dark:hover:bg-white/4"
              }`}
              onClick={() => onSelect(session.id)}
            >
              {isActive && (
                <div className="absolute left-0 top-2.5 bottom-2.5 w-0.5 rounded-full gradient-blue" />
              )}
              <MessageSquare className={`w-3.5 h-3.5 mt-0.5 flex-shrink-0 ${isActive ? "text-primary" : "text-muted-foreground/60"}`} />
              <div className="flex-1 min-w-0">
                <p className={`text-[12px] font-medium truncate leading-snug ${isActive ? "text-foreground" : "text-foreground/70"}`}>
                  {title}
                </p>
                <p className="text-[10px] text-muted-foreground/60 mt-0.5">
                  {topCareer ? `↳ ${topCareer}` : formatDate(session.updatedAt)}
                </p>
              </div>
              <Button
                variant="ghost"
                size="icon"
                className="h-5 w-5 opacity-0 group-hover:opacity-100 flex-shrink-0 text-muted-foreground hover:text-red-400 transition-opacity"
                onClick={(e) => { e.stopPropagation(); onDelete(session.id); }}
              >
                <Trash2 className="w-3 h-3" />
              </Button>
            </div>
          );
        })}
      </div>

      {/* Footer stats */}
      <div className="px-5 py-4 border-t border-border/20">
        <p className="text-[10px] text-muted-foreground/50 font-medium tracking-wide">
          1,300 profiles · 50 career paths
        </p>
      </div>
    </div>
  );
}

/* ── Main Chat page ──────────────────────────────────────────────────────────── */
export default function Chat() {
  const { theme, toggleTheme } = useTheme();
  const { sessions, upsertSession, deleteSession } = useChatSessions();
  const [activeSessionId, setActiveSessionId] = useState<string>(() => generateSessionId());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputValue, setInputValue] = useState("");
  const [chatState, setChatState] = useState<ChatMessageInputState>("greeting");
  const [collected, setCollected] = useState<CollectedProfile>(EMPTY_COLLECTED);
  const [predictions, setPredictions] = useState<EnrichedCareerMatch[] | null>(null);
  const [discoveredCareers, setDiscoveredCareers] = useState<DiscoveredCareer[]>([]);
  const [discoveredOpen, setDiscoveredOpen] = useState(true);
  const [hasStarted, setHasStarted] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [desktopSidebarOpen, setDesktopSidebarOpen] = useState(true);
  const [isReadOnly, setIsReadOnly] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const sendMessageMutation = useSendChatMessage();

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  useEffect(() => { scrollToBottom(); }, [messages, sendMessageMutation.isPending, scrollToBottom]);

  useEffect(() => {
    if (!hasStarted) return;
    const session: ChatSession = {
      id: activeSessionId,
      title: deriveTitle({ id: activeSessionId, title: "", createdAt: "", updatedAt: "", messages, collected, predictions, state: chatState }),
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      messages, collected, predictions, state: chatState,
    };
    upsertSession(session);
  }, [messages, collected, predictions, chatState]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!hasStarted && !isReadOnly) {
      setHasStarted(true);
      sendMessageMutation.mutate(
        { data: { message: "", state: "greeting", collected, sessionId: activeSessionId } },
        {
          onSuccess: (data) => {
            const botMsg: ChatMessage = {
              id: Date.now().toString(),
              role: "bot",
              content: data.response,
              timestamp: new Date().toISOString(),
            };
            setMessages([botMsg]);
            setChatState(data.state as ChatMessageInputState);
            setCollected(data.collected);
          },
        }
      );
    }
  }, [hasStarted, isReadOnly]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleSendMessage = useCallback(() => {
    if (!inputValue.trim() || sendMessageMutation.isPending || chatState === "done" || isReadOnly) return;
    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      content: inputValue.trim(),
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setInputValue("");
    sendMessageMutation.mutate(
      { data: { message: userMsg.content, state: chatState, collected, sessionId: activeSessionId } },
      {
        onSuccess: (data) => {
          const botMsg: ChatMessage = {
            id: (Date.now() + 1).toString(),
            role: "bot",
            content: data.response,
            timestamp: new Date().toISOString(),
          };
          setMessages((prev) => [...prev, botMsg]);
          setChatState(data.state as ChatMessageInputState);
          setCollected(data.collected);
          if (data.predictions) setPredictions(data.predictions as EnrichedCareerMatch[]);
          if ((data as any).discovered_careers?.length) {
            setDiscoveredCareers((data as any).discovered_careers as DiscoveredCareer[]);
          }
        },
      }
    );
  }, [inputValue, sendMessageMutation, chatState, collected, isReadOnly]);

  const handleKeyDown = useCallback((e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSendMessage(); }
  }, [handleSendMessage]);

  const startNewChat = useCallback(() => {
    const newId = generateSessionId();
    setActiveSessionId(newId);
    setMessages([]);
    setChatState("greeting");
    setCollected(EMPTY_COLLECTED);
    setPredictions(null);
    setDiscoveredCareers([]);
    setHasStarted(false);
    setIsReadOnly(false);
    setSidebarOpen(false);
  }, []);

  const loadSession = useCallback((id: string) => {
    const session = sessions.find((s) => s.id === id);
    if (!session) return;
    setActiveSessionId(id);
    setMessages(session.messages);
    setChatState(session.state);
    setCollected(session.collected);
    setPredictions(session.predictions as EnrichedCareerMatch[] | null);
    setHasStarted(true);
    setIsReadOnly(true);
    setSidebarOpen(false);
  }, [sessions]);

  const handleDeleteSession = useCallback((id: string) => {
    deleteSession(id);
    if (id === activeSessionId) startNewChat();
  }, [deleteSession, activeSessionId, startNewChat]);

  return (
    <div className="flex h-[100dvh] bg-background text-foreground overflow-hidden">

      {/* Mobile sidebar overlay */}
      <AnimatePresence>
        {sidebarOpen && (
          <>
            <motion.div
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="fixed inset-0 bg-black/20 backdrop-blur-sm z-30 md:hidden"
              onClick={() => setSidebarOpen(false)}
            />
            <motion.div
              initial={{ x: -264 }} animate={{ x: 0 }} exit={{ x: -264 }}
              transition={{ type: "spring", damping: 32, stiffness: 320 }}
              className="fixed left-0 top-0 bottom-0 z-40 md:hidden shadow-2xl"
            >
              <Sidebar sessions={sessions} activeId={activeSessionId}
                onNewChat={startNewChat} onSelect={loadSession}
                onDelete={handleDeleteSession} onClose={() => setSidebarOpen(false)}
              />
            </motion.div>
          </>
        )}
      </AnimatePresence>

      {/* Desktop sidebar — animated slide */}
      <AnimatePresence initial={false}>
        {desktopSidebarOpen && (
          <motion.div
            key="desktop-sidebar"
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 256, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ type: "spring", damping: 30, stiffness: 280 }}
            className="hidden md:flex flex-shrink-0 overflow-hidden"
          >
            <Sidebar sessions={sessions} activeId={activeSessionId}
              onNewChat={startNewChat} onSelect={loadSession} onDelete={handleDeleteSession}
            />
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main area */}
      <div className="flex-1 flex flex-col overflow-hidden">

        {/* ── Header ── */}
        <header className="flex-none bg-white/80 dark:bg-card/60 backdrop-blur-md border-b border-border/25 z-10 px-5 py-3.5 shadow-[0_1px_12px_rgba(10,77,146,0.06)]">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              {/* Mobile toggle */}
              <button
                className="md:hidden h-8 w-8 flex items-center justify-center rounded-lg text-muted-foreground hover:text-foreground hover:bg-muted/60 transition-all"
                onClick={() => setSidebarOpen(true)}
              >
                <Menu className="w-4 h-4" />
              </button>

              {/* Desktop toggle */}
              <button
                className="hidden md:flex h-8 w-8 items-center justify-center rounded-lg border border-border/40 bg-white/60 dark:bg-card/60 text-muted-foreground hover:text-foreground hover:border-primary/30 transition-all"
                onClick={() => setDesktopSidebarOpen((v) => !v)}
                title={desktopSidebarOpen ? "Hide sidebar" : "Show sidebar"}
              >
                <Menu className="w-4 h-4" />
              </button>

              <div className="flex items-center gap-3">
                <div className="w-8 h-8 rounded-xl flex items-center justify-center gradient-blue shadow-md flex-shrink-0">
                  <Sparkles className="w-4 h-4 text-white" />
                </div>
                <div>
                  <div className="flex items-baseline gap-1.5 leading-none">
                    <span className="forge-title font-black text-[12.5px] tracking-widest text-foreground">
                      PROJECT FORGE
                    </span>
                    <span className="text-primary font-bold text-sm leading-none">·</span>
                    <span className="text-[10px] font-medium text-muted-foreground tracking-wide hidden sm:inline">
                      Future Occupation &amp; Role Guidance Engine
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {isReadOnly && (
                <span className="hidden sm:inline text-[11px] text-primary/70 bg-primary/6 border border-primary/15 px-2.5 py-1 rounded-full font-medium">
                  Viewing past session
                </span>
              )}

              <button
                onClick={toggleTheme}
                className="h-8 w-8 flex items-center justify-center rounded-lg border border-border/40 bg-white/60 dark:bg-card/60 text-muted-foreground hover:text-foreground hover:border-primary/30 transition-all"
                title={theme === "dark" ? "Light mode" : "Dark mode"}
              >
                {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              </button>

              <button
                onClick={startNewChat}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border/40 bg-white/60 dark:bg-card/60 text-muted-foreground hover:text-foreground hover:border-primary/30 text-xs font-medium transition-all"
              >
                <Plus className="w-3 h-3" />
                New
              </button>
            </div>
          </div>
        </header>

        {/* Content */}
        <div className="flex-1 overflow-hidden flex flex-col md:flex-row">

          {/* ── Chat area ── */}
          <div className="flex-1 flex flex-col overflow-hidden">
            <div className="flex-1 overflow-y-auto px-4 py-6 md:px-8 space-y-4">
              <AnimatePresence initial={false}>
                {messages.map((msg) => (
                  <motion.div
                    key={msg.id}
                    initial={{ opacity: 0, y: 10, scale: 0.98 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    transition={{ duration: 0.22, ease: "easeOut" }}
                    className={`flex gap-3 ${msg.role === "user" ? "ml-auto flex-row-reverse max-w-[78%]" : "max-w-[82%]"}`}
                  >
                    {/* Avatar */}
                    <Avatar className={`w-8 h-8 flex-shrink-0 shadow-sm ${
                      msg.role === "user"
                        ? "border-0 overflow-hidden"
                        : "border border-border/40"
                    }`}>
                      {msg.role === "user" ? (
                        <AvatarFallback className="gradient-blue">
                          <User className="w-3.5 h-3.5 text-white" />
                        </AvatarFallback>
                      ) : (
                        <AvatarFallback className="bg-white dark:bg-card text-primary">
                          <Bot className="w-3.5 h-3.5" />
                        </AvatarFallback>
                      )}
                    </Avatar>

                    {/* Bubble */}
                    <div className={`rounded-2xl px-4 py-3 text-[13.5px] leading-relaxed shadow-sm ${
                      msg.role === "user"
                        ? "gradient-blue text-white rounded-tr-sm"
                        : "bg-white dark:bg-card text-foreground border border-border/35 rounded-tl-sm"
                    }`}>
                      <p className="whitespace-pre-wrap">{renderMarkdown(msg.content)}</p>
                    </div>
                  </motion.div>
                ))}
                {sendMessageMutation.isPending && <TypingIndicator key="typing" />}
              </AnimatePresence>
              <div ref={messagesEndRef} className="h-2" />
            </div>

            {/* ── Input ── */}
            <div className="flex-none px-4 py-4 md:px-8 bg-background/70 backdrop-blur-md border-t border-border/20">
              {isReadOnly ? (
                <div className="flex justify-center">
                  <button
                    onClick={startNewChat}
                    className="flex items-center gap-2 px-6 py-2.5 rounded-full gradient-blue text-white text-sm font-semibold shadow-lg hover:opacity-90 transition-opacity"
                  >
                    <Plus className="w-4 h-4" />
                    Start New Session
                  </button>
                </div>
              ) : (
                <>
                  <div className="flex items-center gap-2.5 max-w-3xl mx-auto">
                    <div className="flex-1 relative">
                      <Input
                        value={inputValue}
                        onChange={(e) => setInputValue(e.target.value)}
                        onKeyDown={handleKeyDown}
                        placeholder={chatState === "done" ? "Start a new session to continue…" : "Type your response…"}
                        disabled={sendMessageMutation.isPending}
                        className="bg-white dark:bg-card border-border/35 focus-visible:ring-primary/25 focus-visible:border-primary/40 text-[13.5px] h-11 rounded-xl pl-4 pr-4 shadow-sm placeholder:text-muted-foreground/50"
                        autoFocus
                      />
                    </div>
                    <button
                      onClick={handleSendMessage}
                      disabled={!inputValue.trim() || sendMessageMutation.isPending}
                      className="h-11 w-11 rounded-xl gradient-blue text-white flex items-center justify-center shadow-md hover:opacity-90 active:scale-95 disabled:opacity-30 disabled:cursor-not-allowed transition-all flex-shrink-0"
                    >
                      <Send className="w-4 h-4" />
                    </button>
                  </div>
                  {chatState === "done" && (
                    <motion.div
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      className="mt-3 flex justify-center"
                    >
                      <button
                        onClick={startNewChat}
                        className="flex items-center gap-1.5 px-4 py-1.5 rounded-full border border-border/40 text-muted-foreground hover:text-foreground text-xs font-medium transition-colors hover:border-primary/30"
                      >
                        <RefreshCw className="w-3 h-3" />
                        Start Over
                      </button>
                    </motion.div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* ── Results panel ── */}
          <AnimatePresence>
            {predictions && predictions.length > 0 && (
              <motion.div
                initial={{ opacity: 0, x: 60, width: 0 }}
                animate={{ opacity: 1, x: 0, width: "100%", maxWidth: "360px" }}
                exit={{ opacity: 0, x: 60, width: 0 }}
                transition={{ type: "spring", damping: 28, stiffness: 220 }}
                className="flex-none bg-white dark:bg-card border-l border-border/25 overflow-y-auto shadow-[−4px_0_24px_rgba(10,77,146,0.07)] z-10"
              >
                <div className="p-5 space-y-4">

                  {/* Panel header */}
                  <div className="pb-3 border-b border-border/20">
                    <div className="flex items-center gap-2 mb-0.5">
                      <div className="w-6 h-6 rounded-lg flex items-center justify-center gradient-blue shadow-sm">
                        <Trophy className="w-3 h-3 text-white" />
                      </div>
                      <h2 className="text-sm font-bold tracking-tight text-foreground">Career Matches</h2>
                    </div>
                    <p className="text-[10px] text-muted-foreground/60 forge-title tracking-wider pl-8">
                      PROJECT FORGE · 1,300 profiles · 50 careers
                    </p>
                  </div>

                  <div className="space-y-3">
                    {predictions.map((match, index) => {
                      const isTop = index === 0;
                      const commonSkills = (match as EnrichedCareerMatch).common_skills?.slice(0, 3) ?? [];
                      const commonInterests = (match as EnrichedCareerMatch).common_interests?.slice(0, 2) ?? [];
                      return (
                        <motion.div
                          key={match.career}
                          initial={{ opacity: 0, y: 14 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ delay: index * 0.08 + 0.15, duration: 0.35 }}
                          className={`relative rounded-2xl border p-4 transition-shadow ${
                            isTop
                              ? "border-primary/25 shadow-[0_2px_20px_rgba(10,77,146,0.1)] bg-gradient-to-br from-white to-blue-50/60 dark:from-card dark:to-primary/5"
                              : "border-border/25 bg-white dark:bg-card/60 hover:border-border/50"
                          }`}
                        >
                          {isTop && (
                            <div className="absolute -top-2.5 right-3">
                              <span className="gradient-blue text-white text-[10px] font-bold px-2.5 py-0.5 rounded-full shadow-md flex items-center gap-1">
                                <Trophy className="w-2.5 h-2.5" /> Top Match
                              </span>
                            </div>
                          )}

                          <div className="flex justify-between items-start mb-2.5">
                            <h3 className={`font-semibold leading-snug ${isTop ? "text-sm text-foreground" : "text-xs text-foreground/85"}`}>
                              {match.career}
                            </h3>
                            <span className={`font-bold text-sm ml-2 tabular-nums ${isTop ? "text-primary" : "text-muted-foreground"}`}>
                              {match.match_percentage}%
                            </span>
                          </div>

                          {/* Match bar */}
                          <div className="h-1 w-full bg-muted/60 rounded-full overflow-hidden mb-3">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${match.match_percentage}%` }}
                              transition={{ duration: 1, delay: index * 0.08 + 0.35, ease: "easeOut" }}
                              className={`h-full rounded-full ${isTop ? "gradient-blue shadow-[0_0_6px_rgba(10,77,146,0.4)]" : "bg-primary/40"}`}
                            />
                          </div>

                          {(commonSkills.length > 0 || commonInterests.length > 0) && (
                            <div className="space-y-1">
                              {commonSkills.length > 0 && (
                                <p className="text-[11px] text-muted-foreground">
                                  <span className="font-medium text-foreground/60">Skills:</span>{" "}
                                  {commonSkills.join(", ")}
                                </p>
                              )}
                              {commonInterests.length > 0 && (
                                <p className="text-[11px] text-muted-foreground">
                                  <span className="font-medium text-foreground/60">Interests:</span>{" "}
                                  {commonInterests.join(", ")}
                                </p>
                              )}
                            </div>
                          )}

                          <p className="text-[10px] text-muted-foreground/50 mt-2">
                            From {match.profile_count} matching profiles
                          </p>
                        </motion.div>
                      );
                    })}
                  </div>

                  {/* ── AI Discoveries section ── */}
                  <AnimatePresence>
                    {discoveredCareers.length > 0 && (
                      <motion.div
                        initial={{ opacity: 0, y: 10 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ delay: 0.5, duration: 0.4 }}
                        className="mt-5"
                      >
                        {/* Section header */}
                        <button
                          onClick={() => setDiscoveredOpen((v) => !v)}
                          className="w-full flex items-center justify-between pb-3 border-b border-border/20 group"
                        >
                          <div className="flex items-center gap-2">
                            <div className="w-6 h-6 rounded-lg flex items-center justify-center bg-gradient-to-br from-violet-500 to-teal-500 shadow-sm">
                              <Zap className="w-3 h-3 text-white" />
                            </div>
                            <div className="text-left">
                              <h2 className="text-sm font-bold tracking-tight text-foreground">AI Discoveries</h2>
                              <p className="text-[10px] text-muted-foreground/60 forge-title tracking-wider">
                                NOVEL · EMERGING · NICHE
                              </p>
                            </div>
                          </div>
                          <span className="text-muted-foreground/50 group-hover:text-muted-foreground transition-colors">
                            {discoveredOpen
                              ? <ChevronUp className="w-4 h-4" />
                              : <ChevronDown className="w-4 h-4" />
                            }
                          </span>
                        </button>

                        <AnimatePresence>
                          {discoveredOpen && (
                            <motion.div
                              initial={{ height: 0, opacity: 0 }}
                              animate={{ height: "auto", opacity: 1 }}
                              exit={{ height: 0, opacity: 0 }}
                              transition={{ duration: 0.28, ease: "easeInOut" }}
                              className="overflow-hidden"
                            >
                              <div className="space-y-3 pt-3">
                                {discoveredCareers.map((dc, idx) => (
                                  <motion.div
                                    key={dc.career}
                                    initial={{ opacity: 0, y: 12 }}
                                    animate={{ opacity: 1, y: 0 }}
                                    transition={{ delay: idx * 0.1 + 0.1, duration: 0.3 }}
                                    className="relative rounded-2xl border border-violet-200/50 dark:border-violet-800/30 bg-gradient-to-br from-white to-violet-50/40 dark:from-card dark:to-violet-900/10 p-4"
                                  >
                                    {/* AI Discovery badge */}
                                    <div className="absolute -top-2.5 right-3">
                                      <span className="text-white text-[10px] font-bold px-2.5 py-0.5 rounded-full shadow-md flex items-center gap-1 bg-gradient-to-r from-violet-500 to-teal-500">
                                        <Zap className="w-2.5 h-2.5" /> AI Discovery
                                      </span>
                                    </div>

                                    <h3 className="text-sm font-semibold text-foreground leading-snug mb-1.5 pr-2">
                                      {dc.career}
                                    </h3>

                                    {dc.description && (
                                      <p className="text-[11.5px] text-muted-foreground leading-relaxed mb-3">
                                        {dc.description}
                                      </p>
                                    )}

                                    {dc.required_skills?.length > 0 && (
                                      <div className="flex flex-wrap gap-1 mb-2">
                                        {dc.required_skills.slice(0, 4).map((sk) => (
                                          <span
                                            key={sk}
                                            className="text-[10px] px-2 py-0.5 rounded-full bg-violet-100/80 dark:bg-violet-900/30 text-violet-700 dark:text-violet-300 font-medium border border-violet-200/50 dark:border-violet-700/30"
                                          >
                                            {sk}
                                          </span>
                                        ))}
                                      </div>
                                    )}

                                    <p className="text-[10px] font-medium flex items-center gap-1 mt-1 text-teal-600/70 dark:text-teal-400/60">
                                      <span className={`inline-block w-1.5 h-1.5 rounded-full ${dc.already_in_dataset ? "bg-amber-400/70" : "bg-teal-500/60"}`} />
                                      {dc.already_in_dataset ? "Already in dataset" : "Added to dataset"}
                                    </p>
                                  </motion.div>
                                ))}
                              </div>
                            </motion.div>
                          )}
                        </AnimatePresence>
                      </motion.div>
                    )}
                  </AnimatePresence>

                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
