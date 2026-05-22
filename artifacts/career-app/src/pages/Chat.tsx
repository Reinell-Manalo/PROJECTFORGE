import { useState, useRef, useEffect, useCallback, KeyboardEvent } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useSendChatMessage } from "@workspace/api-client-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import {
  Send, RefreshCw, Bot, User, Sparkles, Trophy,
  Plus, MessageSquare, Menu, X, Trash2,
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

const EMPTY_COLLECTED: CollectedProfile = { skills: [], interests: [], hobbies: [] };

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

function TypingIndicator() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="flex gap-3 max-w-[85%]"
    >
      <Avatar className="w-8 h-8 border border-border/80 shadow-sm flex-shrink-0">
        <AvatarFallback className="bg-card text-white"><Bot className="w-4 h-4" /></AvatarFallback>
      </Avatar>
      <div className="bg-card border border-border/50 rounded-2xl rounded-tl-sm px-4 py-4 shadow-sm flex items-center gap-1.5 h-[46px]">
        {[0, 0.2, 0.4].map((delay, i) => (
          <motion.div
            key={i}
            animate={{ y: [0, -4, 0] }}
            transition={{ duration: 0.6, repeat: Infinity, delay }}
            className="w-1.5 h-1.5 bg-muted-foreground rounded-full"
          />
        ))}
      </div>
    </motion.div>
  );
}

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
    <div className="flex flex-col h-full bg-[#0d1117] border-r border-border/40 w-64 flex-shrink-0">
      {/* Sidebar header */}
      <div className="flex items-center justify-between px-4 py-4 border-b border-border/40">
        <div className="flex items-center gap-2 text-white font-semibold text-sm">
          <Sparkles className="w-4 h-4 text-primary" />
          CareerAI
        </div>
        {onClose && (
          <Button variant="ghost" size="icon" className="h-7 w-7 text-muted-foreground hover:text-white" onClick={onClose}>
            <X className="w-4 h-4" />
          </Button>
        )}
      </div>

      {/* New Chat button */}
      <div className="px-3 pt-3 pb-2">
        <Button
          onClick={onNewChat}
          className="w-full justify-start gap-2 bg-primary/10 hover:bg-primary/20 text-primary border border-primary/20 rounded-lg h-9 text-sm font-medium"
          variant="ghost"
        >
          <Plus className="w-4 h-4" />
          New Chat
        </Button>
      </div>

      {/* Session list */}
      <div className="flex-1 overflow-y-auto px-2 py-1 space-y-0.5">
        {sessions.length === 0 && (
          <p className="text-xs text-muted-foreground text-center mt-8 px-4">
            Your chats will appear here
          </p>
        )}
        {sessions.map((session) => {
          const isActive = session.id === activeId;
          const title = deriveTitle(session);
          const topCareer = session.predictions?.[0]?.career;
          return (
            <div
              key={session.id}
              className={`group relative flex items-start gap-2 px-3 py-2.5 rounded-lg cursor-pointer transition-colors ${
                isActive
                  ? "bg-primary/10 text-white"
                  : "text-muted-foreground hover:bg-white/5 hover:text-white"
              }`}
              onClick={() => onSelect(session.id)}
            >
              <MessageSquare className="w-3.5 h-3.5 mt-0.5 flex-shrink-0 opacity-60" />
              <div className="flex-1 min-w-0">
                <p className="text-xs font-medium truncate leading-tight">{title}</p>
                <p className="text-[10px] opacity-50 mt-0.5">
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
    </div>
  );
}

export default function Chat() {
  const { sessions, upsertSession, deleteSession } = useChatSessions();
  const [activeSessionId, setActiveSessionId] = useState<string>(() => generateSessionId());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputValue, setInputValue] = useState("");
  const [chatState, setChatState] = useState<ChatMessageInputState>("greeting");
  const [collected, setCollected] = useState<CollectedProfile>(EMPTY_COLLECTED);
  const [predictions, setPredictions] = useState<EnrichedCareerMatch[] | null>(null);
  const [hasStarted, setHasStarted] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [isReadOnly, setIsReadOnly] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const sendMessageMutation = useSendChatMessage();

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  useEffect(() => { scrollToBottom(); }, [messages, sendMessageMutation.isPending, scrollToBottom]);

  // Auto-save current session whenever state changes
  useEffect(() => {
    if (!hasStarted) return;
    const session: ChatSession = {
      id: activeSessionId,
      title: deriveTitle({ id: activeSessionId, title: "", createdAt: "", updatedAt: "", messages, collected, predictions, state: chatState }),
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      messages,
      collected,
      predictions,
      state: chatState,
    };
    upsertSession(session);
  }, [messages, collected, predictions, chatState]); // eslint-disable-line react-hooks/exhaustive-deps

  // Initial greeting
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
          if (data.predictions) {
            setPredictions(data.predictions as EnrichedCareerMatch[]);
          }
        },
      }
    );
  }, [inputValue, sendMessageMutation, chatState, collected, isReadOnly]);

  const handleKeyDown = useCallback((e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  }, [handleSendMessage]);

  const startNewChat = useCallback(() => {
    const newId = generateSessionId();
    setActiveSessionId(newId);
    setMessages([]);
    setChatState("greeting");
    setCollected(EMPTY_COLLECTED);
    setPredictions(null);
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
    if (id === activeSessionId) {
      startNewChat();
    }
  }, [deleteSession, activeSessionId, startNewChat]);

  return (
    <div className="flex h-[100dvh] bg-background text-foreground overflow-hidden">
      {/* Mobile sidebar overlay */}
      <AnimatePresence>
        {sidebarOpen && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 bg-black/50 z-30 md:hidden"
              onClick={() => setSidebarOpen(false)}
            />
            <motion.div
              initial={{ x: -256 }}
              animate={{ x: 0 }}
              exit={{ x: -256 }}
              transition={{ type: "spring", damping: 30, stiffness: 300 }}
              className="fixed left-0 top-0 bottom-0 z-40 md:hidden"
            >
              <Sidebar
                sessions={sessions}
                activeId={activeSessionId}
                onNewChat={startNewChat}
                onSelect={loadSession}
                onDelete={handleDeleteSession}
                onClose={() => setSidebarOpen(false)}
              />
            </motion.div>
          </>
        )}
      </AnimatePresence>

      {/* Desktop sidebar — always visible */}
      <div className="hidden md:flex">
        <Sidebar
          sessions={sessions}
          activeId={activeSessionId}
          onNewChat={startNewChat}
          onSelect={loadSession}
          onDelete={handleDeleteSession}
        />
      </div>

      {/* Main area */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Header */}
        <header className="flex-none border-b border-border/50 bg-card/50 backdrop-blur-sm z-10 px-4 py-3 shadow-sm">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              {/* Mobile sidebar toggle */}
              <Button
                variant="ghost"
                size="icon"
                className="md:hidden h-8 w-8 text-muted-foreground hover:text-white"
                onClick={() => setSidebarOpen(true)}
              >
                <Menu className="w-4 h-4" />
              </Button>
              <div className="flex items-center gap-2">
                <div className="bg-primary/20 p-1.5 rounded-lg text-primary">
                  <Sparkles className="w-4 h-4" />
                </div>
                <div>
                  <h1 className="text-base font-bold tracking-tight text-white leading-tight">CareerAI</h1>
                  <p className="text-[10px] text-muted-foreground font-medium">Your personal career architect</p>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {isReadOnly && (
                <span className="text-[11px] text-muted-foreground bg-card border border-border/50 px-2 py-1 rounded-full">
                  Viewing past chat
                </span>
              )}
              <Button
                variant="outline"
                size="sm"
                onClick={startNewChat}
                className="text-muted-foreground hover:text-white border-border/50 hover:bg-card h-8 text-xs"
              >
                <Plus className="w-3.5 h-3.5 mr-1.5" />
                New Chat
              </Button>
            </div>
          </div>
        </header>

        {/* Content: chat + results panel */}
        <div className="flex-1 overflow-hidden flex flex-col md:flex-row">
          {/* Chat area */}
          <div className="flex-1 flex flex-col overflow-hidden">
            <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-5">
              <AnimatePresence initial={false}>
                {messages.map((msg) => (
                  <motion.div
                    key={msg.id}
                    initial={{ opacity: 0, y: 12, scale: 0.98 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    transition={{ duration: 0.25, ease: "easeOut" }}
                    className={`flex gap-3 ${msg.role === "user" ? "ml-auto flex-row-reverse max-w-[80%]" : "max-w-[85%]"}`}
                  >
                    <Avatar className={`w-8 h-8 border shadow-sm flex-shrink-0 ${msg.role === "user" ? "border-primary/30" : "border-border/80"}`}>
                      {msg.role === "user" ? (
                        <AvatarFallback className="bg-primary/10 text-primary"><User className="w-3.5 h-3.5" /></AvatarFallback>
                      ) : (
                        <AvatarFallback className="bg-card text-white"><Bot className="w-3.5 h-3.5" /></AvatarFallback>
                      )}
                    </Avatar>
                    <div
                      className={`rounded-2xl px-4 py-3 shadow-sm text-[14px] leading-relaxed ${
                        msg.role === "user"
                          ? "bg-primary text-primary-foreground rounded-tr-sm"
                          : "bg-card text-card-foreground border border-border/50 rounded-tl-sm"
                      }`}
                    >
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    </div>
                  </motion.div>
                ))}

                {sendMessageMutation.isPending && <TypingIndicator key="typing" />}
              </AnimatePresence>
              <div ref={messagesEndRef} className="h-1" />
            </div>

            {/* Input area */}
            <div className="flex-none px-4 py-3 bg-background/80 backdrop-blur-md border-t border-border/50">
              {isReadOnly ? (
                <div className="flex justify-center">
                  <Button
                    onClick={startNewChat}
                    className="rounded-full px-6 bg-primary hover:bg-primary/90 text-primary-foreground text-sm"
                  >
                    <Plus className="w-4 h-4 mr-2" />
                    Start New Chat
                  </Button>
                </div>
              ) : (
                <>
                  <div className="relative flex items-center gap-2 max-w-3xl mx-auto">
                    <Input
                      value={inputValue}
                      onChange={(e) => setInputValue(e.target.value)}
                      onKeyDown={handleKeyDown}
                      placeholder={chatState === "done" ? "Type 'start over' or click New Chat" : "Type your response..."}
                      disabled={sendMessageMutation.isPending}
                      className="flex-1 bg-card/80 border-border/50 focus-visible:ring-primary/50 text-[14px] h-11 shadow-sm rounded-xl px-4"
                      autoFocus
                    />
                    <Button
                      onClick={handleSendMessage}
                      disabled={!inputValue.trim() || sendMessageMutation.isPending}
                      size="icon"
                      className="h-11 w-11 rounded-xl bg-primary hover:bg-primary/90 text-primary-foreground shadow-md shrink-0"
                    >
                      <Send className="w-4 h-4" />
                    </Button>
                  </div>
                  {chatState === "done" && (
                    <motion.div
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      className="mt-3 flex justify-center"
                    >
                      <Button
                        onClick={startNewChat}
                        variant="secondary"
                        className="rounded-full px-5 bg-card border border-border hover:bg-muted text-white text-sm h-8"
                      >
                        <RefreshCw className="w-3.5 h-3.5 mr-2" />
                        Start New Chat
                      </Button>
                    </motion.div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* Results panel */}
          <AnimatePresence>
            {predictions && predictions.length > 0 && (
              <motion.div
                initial={{ opacity: 0, x: 80, width: 0 }}
                animate={{ opacity: 1, x: 0, width: "100%", maxWidth: "380px" }}
                exit={{ opacity: 0, x: 80, width: 0 }}
                transition={{ type: "spring", damping: 28, stiffness: 220 }}
                className="flex-none bg-card border-l border-border/50 overflow-y-auto shadow-2xl z-10"
              >
                <div className="p-5 space-y-5">
                  <div>
                    <h2 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
                      <Sparkles className="w-5 h-5 text-primary" />
                      Career Matches
                    </h2>
                    <p className="text-xs text-muted-foreground mt-0.5">
                      Matched against 1,000 real career profiles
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
                          initial={{ opacity: 0, y: 16 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ delay: index * 0.1 + 0.2, duration: 0.4 }}
                          className={`relative rounded-xl border p-4 ${
                            isTop
                              ? "bg-primary/5 border-primary/40 shadow-[0_0_20px_rgba(59,130,246,0.08)]"
                              : "bg-background/40 border-border/40"
                          }`}
                        >
                          {isTop && (
                            <div className="absolute -top-2.5 -right-2">
                              <span className="bg-primary text-primary-foreground text-[10px] font-bold px-2.5 py-0.5 rounded-full shadow flex items-center gap-1">
                                <Trophy className="w-2.5 h-2.5" /> Top Match
                              </span>
                            </div>
                          )}

                          <div className="flex justify-between items-start mb-2">
                            <h3 className={`font-semibold leading-tight ${isTop ? "text-base text-white" : "text-sm text-white/90"}`}>
                              {match.career}
                            </h3>
                            <span className={`font-bold text-base ml-2 ${isTop ? "text-primary" : "text-muted-foreground"}`}>
                              {match.match_percentage}%
                            </span>
                          </div>

                          <div className="h-1.5 w-full bg-muted rounded-full overflow-hidden mb-3">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${match.match_percentage}%` }}
                              transition={{ duration: 0.9, delay: index * 0.1 + 0.4, ease: "easeOut" }}
                              className={`h-full rounded-full ${isTop ? "bg-primary shadow-[0_0_8px_rgba(59,130,246,0.5)]" : "bg-primary/60"}`}
                            />
                          </div>

                          {/* CSV-sourced context */}
                          {(commonSkills.length > 0 || commonInterests.length > 0) && (
                            <div className="space-y-1">
                              {commonSkills.length > 0 && (
                                <p className="text-[11px] text-muted-foreground">
                                  <span className="text-white/60 font-medium">Common skills:</span>{" "}
                                  {commonSkills.join(", ")}
                                </p>
                              )}
                              {commonInterests.length > 0 && (
                                <p className="text-[11px] text-muted-foreground">
                                  <span className="text-white/60 font-medium">Common interests:</span>{" "}
                                  {commonInterests.join(", ")}
                                </p>
                              )}
                            </div>
                          )}

                          <p className="text-[10px] text-muted-foreground mt-2">
                            From {match.profile_count} matching profiles in dataset
                          </p>
                        </motion.div>
                      );
                    })}
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
