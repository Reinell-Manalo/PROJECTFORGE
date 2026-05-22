import { useState, useCallback } from "react";
import { CareerMatch, ChatMessageInputState, CollectedProfile } from "@workspace/api-client-react";

export type ChatMessage = {
  id: string;
  role: "user" | "bot";
  content: string;
  timestamp: string;
};

export type ChatSession = {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
  collected: CollectedProfile;
  predictions: CareerMatch[] | null;
  state: ChatMessageInputState;
};

const STORAGE_KEY = "career_ai_sessions";
const MAX_SESSIONS = 50;

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveSessions(sessions: ChatSession[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, MAX_SESSIONS)));
  } catch {
    // storage full — ignore
  }
}

export function generateSessionId() {
  return `session_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

export function deriveTitle(session: ChatSession): string {
  if (session.predictions && session.predictions.length > 0) {
    return `Career: ${session.predictions[0].career}`;
  }
  const firstUser = session.messages.find((m) => m.role === "user");
  if (firstUser) {
    const text = firstUser.content.trim();
    return text.length > 36 ? text.slice(0, 36) + "…" : text;
  }
  return "New Chat";
}

export function useChatSessions() {
  const [sessions, setSessions] = useState<ChatSession[]>(loadSessions);

  const upsertSession = useCallback((session: ChatSession) => {
    setSessions((prev) => {
      const idx = prev.findIndex((s) => s.id === session.id);
      let next: ChatSession[];
      if (idx >= 0) {
        next = [...prev];
        next[idx] = session;
      } else {
        next = [session, ...prev];
      }
      saveSessions(next);
      return next;
    });
  }, []);

  const deleteSession = useCallback((id: string) => {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      saveSessions(next);
      return next;
    });
  }, []);

  const getSession = useCallback(
    (id: string) => sessions.find((s) => s.id === id) ?? null,
    [sessions]
  );

  return { sessions, upsertSession, deleteSession, getSession };
}
