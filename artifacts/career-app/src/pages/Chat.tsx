import { useState, useRef, useEffect, KeyboardEvent } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useSendChatMessage } from "@workspace/api-client-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Send, RefreshCw, Bot, User, Sparkles, Trophy } from "lucide-react";
import { CareerMatch, ChatMessageInputState, CollectedProfile } from "@workspace/api-client-react";
import { Progress } from "@/components/ui/progress";

export type ChatMessage = {
  id: string;
  role: "user" | "bot";
  content: string;
  timestamp: Date;
};

export default function Chat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputValue, setInputValue] = useState("");
  const [chatState, setChatState] = useState<ChatMessageInputState>("greeting");
  const [collected, setCollected] = useState<CollectedProfile>({ skills: [], interests: [], hobbies: [] });
  const [predictions, setPredictions] = useState<CareerMatch[] | null>(null);
  const [hasStarted, setHasStarted] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  
  const sendMessageMutation = useSendChatMessage();

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, sendMessageMutation.isPending]);

  // Initial bot greeting
  useEffect(() => {
    if (!hasStarted) {
      setHasStarted(true);
      sendMessageMutation.mutate({
        data: { message: "", state: "greeting", collected }
      }, {
        onSuccess: (data) => {
          setMessages([
            { id: Date.now().toString(), role: "bot", content: data.response, timestamp: new Date() }
          ]);
          setChatState(data.state as ChatMessageInputState);
          setCollected(data.collected);
          if (data.predictions) {
            setPredictions(data.predictions);
          }
        }
      });
    }
  }, [hasStarted, collected, sendMessageMutation]);

  const handleSendMessage = () => {
    if (!inputValue.trim() || sendMessageMutation.isPending || chatState === "done") return;

    const userMessage: ChatMessage = {
      id: Date.now().toString(),
      role: "user",
      content: inputValue.trim(),
      timestamp: new Date()
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputValue("");

    sendMessageMutation.mutate({
      data: { message: userMessage.content, state: chatState, collected }
    }, {
      onSuccess: (data) => {
        const botMessage: ChatMessage = {
          id: (Date.now() + 1).toString(),
          role: "bot",
          content: data.response,
          timestamp: new Date()
        };
        setMessages((prev) => [...prev, botMessage]);
        setChatState(data.state as ChatMessageInputState);
        setCollected(data.collected);
        if (data.predictions) {
          setPredictions(data.predictions);
        }
      }
    });
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleStartOver = () => {
    setMessages([]);
    setChatState("greeting");
    setCollected({ skills: [], interests: [], hobbies: [] });
    setPredictions(null);
    setHasStarted(false);
  };

  return (
    <div className="flex flex-col h-[100dvh] bg-background text-foreground overflow-hidden">
      {/* Header */}
      <header className="flex-none border-b border-border/50 bg-card/50 backdrop-blur-sm z-10 p-4 shadow-sm">
        <div className="max-w-4xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="bg-primary/20 p-2 rounded-lg text-primary">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white leading-tight">CareerAI</h1>
              <p className="text-xs text-muted-foreground font-medium">Your personal career architect</p>
            </div>
          </div>
          {chatState === "done" && (
            <Button variant="outline" size="sm" onClick={handleStartOver} className="text-muted-foreground hover:text-white border-border/50 hover:bg-card">
              <RefreshCw className="w-4 h-4 mr-2" />
              Start Over
            </Button>
          )}
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 overflow-hidden relative flex flex-col md:flex-row max-w-6xl mx-auto w-full">
        {/* Chat Section */}
        <div className="flex-1 flex flex-col h-full overflow-hidden border-r border-transparent md:border-border/30">
          <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-6">
            <AnimatePresence initial={false}>
              {messages.map((msg) => (
                <motion.div
                  key={msg.id}
                  initial={{ opacity: 0, y: 10, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  transition={{ duration: 0.3, ease: "easeOut" }}
                  className={`flex gap-4 max-w-[85%] ${msg.role === "user" ? "ml-auto flex-row-reverse" : ""}`}
                >
                  <Avatar className={`w-8 h-8 md:w-10 md:h-10 border shadow-sm flex-shrink-0 ${msg.role === "user" ? "border-primary/30" : "border-border/80"}`}>
                    {msg.role === "user" ? (
                      <AvatarFallback className="bg-primary/10 text-primary"><User className="w-4 h-4" /></AvatarFallback>
                    ) : (
                      <AvatarFallback className="bg-card text-white"><Bot className="w-4 h-4" /></AvatarFallback>
                    )}
                  </Avatar>
                  <div
                    className={`rounded-2xl px-4 py-3 shadow-sm ${
                      msg.role === "user"
                        ? "bg-primary text-primary-foreground rounded-tr-sm"
                        : "bg-card text-card-foreground border border-border/50 rounded-tl-sm leading-relaxed"
                    }`}
                  >
                    <p className="whitespace-pre-wrap text-[15px]">{msg.content}</p>
                  </div>
                </motion.div>
              ))}
              
              {/* Typing Indicator */}
              {sendMessageMutation.isPending && (
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="flex gap-4 max-w-[85%]"
                >
                  <Avatar className="w-8 h-8 md:w-10 md:h-10 border border-border/80 shadow-sm flex-shrink-0">
                    <AvatarFallback className="bg-card text-white"><Bot className="w-4 h-4" /></AvatarFallback>
                  </Avatar>
                  <div className="bg-card text-card-foreground border border-border/50 rounded-2xl rounded-tl-sm px-4 py-4 shadow-sm flex items-center gap-1.5 h-[46px]">
                    <motion.div
                      animate={{ y: [0, -3, 0] }}
                      transition={{ duration: 0.6, repeat: Infinity, delay: 0 }}
                      className="w-1.5 h-1.5 bg-muted-foreground rounded-full"
                    />
                    <motion.div
                      animate={{ y: [0, -3, 0] }}
                      transition={{ duration: 0.6, repeat: Infinity, delay: 0.2 }}
                      className="w-1.5 h-1.5 bg-muted-foreground rounded-full"
                    />
                    <motion.div
                      animate={{ y: [0, -3, 0] }}
                      transition={{ duration: 0.6, repeat: Infinity, delay: 0.4 }}
                      className="w-1.5 h-1.5 bg-muted-foreground rounded-full"
                    />
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
            <div ref={messagesEndRef} className="h-px" />
          </div>

          {/* Input Area */}
          <div className="flex-none p-4 md:p-6 bg-background/80 backdrop-blur-md border-t border-border/50">
            <div className="relative flex items-end gap-2 max-w-3xl mx-auto">
              <Input
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={chatState === "done" ? "Session complete." : "Type your response..."}
                disabled={sendMessageMutation.isPending || chatState === "done"}
                className="flex-1 bg-card/80 border-border/50 focus-visible:ring-primary/50 text-[15px] h-12 shadow-sm rounded-xl px-4"
                autoFocus
              />
              <Button
                onClick={handleSendMessage}
                disabled={!inputValue.trim() || sendMessageMutation.isPending || chatState === "done"}
                size="icon"
                className="h-12 w-12 rounded-xl bg-primary hover:bg-primary/90 text-primary-foreground shadow-md transition-all shrink-0"
              >
                <Send className="w-5 h-5" />
              </Button>
            </div>
            {chatState === "done" && (
              <motion.div 
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-4 flex justify-center"
              >
                <Button onClick={handleStartOver} variant="secondary" className="rounded-full px-6 bg-card border border-border hover:bg-muted text-white">
                  <RefreshCw className="w-4 h-4 mr-2" />
                  Restart Analysis
                </Button>
              </motion.div>
            )}
          </div>
        </div>

        {/* Results Panel */}
        <AnimatePresence>
          {predictions && predictions.length > 0 && (
            <motion.div
              initial={{ opacity: 0, x: 100, width: 0 }}
              animate={{ opacity: 1, x: 0, width: "100%", maxWidth: "420px" }}
              exit={{ opacity: 0, x: 100, width: 0 }}
              transition={{ type: "spring", damping: 25, stiffness: 200 }}
              className="flex-none bg-card border-l border-border/50 overflow-y-auto w-full md:w-[400px] xl:w-[450px] shadow-2xl z-20"
            >
              <div className="p-6 md:p-8 space-y-8">
                <div className="space-y-2">
                  <h2 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
                    <Sparkles className="w-6 h-6 text-primary" />
                    Career Matches
                  </h2>
                  <p className="text-muted-foreground text-sm">Based on your unique profile</p>
                </div>

                <div className="space-y-4">
                  {predictions.map((match, index) => {
                    const isTop = index === 0;
                    return (
                      <motion.div
                        key={match.career}
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ delay: index * 0.15 + 0.3, duration: 0.5 }}
                        className={`relative rounded-xl border p-5 ${
                          isTop 
                            ? "bg-primary/5 border-primary/40 shadow-[0_0_20px_rgba(59,130,246,0.1)]" 
                            : "bg-background/50 border-border/50"
                        }`}
                      >
                        {isTop && (
                          <div className="absolute -top-3 -right-2">
                            <span className="bg-primary text-primary-foreground text-xs font-bold px-3 py-1 rounded-full shadow-md flex items-center gap-1">
                              <Trophy className="w-3 h-3" /> Top Match
                            </span>
                          </div>
                        )}
                        <div className="flex justify-between items-start mb-3">
                          <h3 className={`font-semibold tracking-tight leading-tight ${isTop ? "text-xl text-white" : "text-lg text-white/90"}`}>
                            {match.career}
                          </h3>
                          <span className={`font-bold text-xl ${isTop ? "text-primary" : "text-muted-foreground"}`}>
                            {match.match_percentage}%
                          </span>
                        </div>
                        
                        <div className="space-y-2">
                          <div className="h-2 w-full bg-muted rounded-full overflow-hidden">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${match.match_percentage}%` }}
                              transition={{ duration: 1, delay: index * 0.15 + 0.5, ease: "easeOut" }}
                              className={`h-full rounded-full ${isTop ? "bg-primary shadow-[0_0_10px_rgba(59,130,246,0.5)]" : "bg-primary/70"}`}
                            />
                          </div>
                          <p className="text-xs text-muted-foreground">
                            Based on {match.profile_count} matching traits
                          </p>
                        </div>
                      </motion.div>
                    );
                  })}
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
