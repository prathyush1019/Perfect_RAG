"""
RAG Answer Engine: In-takes retrieved vector/hybrid chunks from Qdrant
and synthesizes precise, grounded, hallucination-free answers using fast LLMs.
Supports Cloudflare Workers AI (Llama 3.1 8B, Llama 3.3 70B, Mistral 7B)
and Google Gemini API.
"""

import os
import time
import requests
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
load_dotenv()


LLM_MODELS = [
    {
        "id": "@cf/meta/llama-3.1-8b-instruct",
        "name": "Meta Llama 3.1 8B Instruct (Cloudflare AI)",
        "badge": "⚡ Ultra-Fast (~800ms)",
        "provider": "cloudflare",
        "default": True
    },
    {
        "id": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "name": "Meta Llama 3.3 70B Instruct (Cloudflare AI)",
        "badge": "🧠 Deep Reasoning (70B)",
        "provider": "cloudflare",
        "default": False
    },
    {
        "id": "@cf/mistral/mistral-7b-instruct-v0.1",
        "name": "Mistral 7B Instruct (Cloudflare AI)",
        "badge": "🌪️ Mistral 7B",
        "provider": "cloudflare",
        "default": False
    },
    {
        "id": "gemini-3-flash-preview",
        "name": "Google Gemini 3.5 Flash",
        "badge": "✨ Google Gemini",
        "provider": "gemini",
        "default": False
    }
]


class RAGAnswerEngine:
    """
    Synthesizes natural language answers to user queries grounded strictly
    in retrieved document chunks from the Qdrant hybrid vector store.
    """

    def __init__(
        self,
        account_id: Optional[str] = None,
        api_token: Optional[str] = None,
        gemini_api_key: Optional[str] = None
    ):
        self.account_id = account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        self.api_token = api_token or os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()

    def format_context_blocks(self, chunks: List[Dict[str, Any]], max_chunks: int = 5) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Formats top retrieved chunks into structured context blocks with
        verbatim text, source document tags, and section breadcrumbs.
        """
        if not chunks:
            return "", []

        selected = chunks[:max_chunks]
        context_parts = []
        citations = []

        for idx, c in enumerate(selected, 1):
            doc_name = c.get("doc_name") or c.get("metadata", {}).get("doc_title", "Document")
            chunk_id = c.get("chunk_id", idx)
            p_num = c.get("page_number") or c.get("metadata", {}).get("page_number", 1)
            try:
                p_num = int(p_num)
            except Exception:
                p_num = 1
            score = c.get("score", 0.0)
            score_pct = f"{round(score * 100, 1)}%" if score else "N/A"
            grounding = c.get("context_grounding") or c.get("metadata", {}).get("context_grounding", "")
            raw_text = (c.get("text") or c.get("raw_text") or "").strip()

            header = f"[Source #{idx} | Doc: {doc_name} | Page {p_num} | Chunk #{chunk_id} | Similarity: {score_pct}]"
            if grounding:
                header += f"\n{grounding}"

            context_parts.append(f"{header}\n{raw_text}")
            citations.append({
                "source_index": idx,
                "doc_name": doc_name,
                "page_number": p_num,
                "chunk_id": chunk_id,
                "score": score,
                "context_grounding": grounding,
                "preview": raw_text[:140] + "..." if len(raw_text) > 140 else raw_text
            })

        formatted_context = "\n\n---\n\n".join(context_parts)
        return formatted_context, citations

    def answer_question(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model_id: str = "@cf/meta/llama-3.1-8b-instruct",
        max_tokens: int = 512,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        """
        Generates a direct, grounded answer to the query using the provided chunks.
        """
        query = (query or "").strip()
        if not query:
            return {
                "status": "error",
                "error": "Query cannot be empty",
                "answer": "Please provide a valid question to answer."
            }

        if not chunks:
            system_prompt = (
                "You are Dakini Copilot, an insightful, polite, and helpful AI assistant specialized in document intelligence.\n"
                "The user is asking a question while viewing a document, but no matching excerpts were found in the document.\n\n"
                "Guidelines:\n"
                "1. If the question is about a general concept, term, or topic (e.g. RAG, technology, business concepts, general definitions):\n"
                "   - Politely and helpfully explain the topic using your AI foundational knowledge.\n"
                "   - Courteously clarify that while this topic is outside the scope of or not covered in the connected document, you are glad to provide the explanation.\n"
                "   - Maintain a warm, polite, and professional tone (e.g. 'While this is not directly covered in or relevant to the connected document, I am happy to explain: ... If you have any questions regarding the document itself, please feel free to ask!').\n"
                "2. If the question asks for specific proprietary figures, pricing, or details that depend entirely on the document (e.g. 'what is the price', 'what is the rent', 'what is the penalty clause'):\n"
                "   - Politely explain that the connected document does not specify or contain this pricing/data.\n"
                "3. Never hallucinate page numbers or pretend this information was extracted from a document page."
            )
            user_content = f"User Question: {query}\n\nPolite Answer:"
            if model_id.startswith("@cf/") or "llama" in model_id.lower() or "mistral" in model_id.lower():
                return self._call_cloudflare(model_id, system_prompt, user_content, [], max_tokens, 0.3)
            elif "gemini" in model_id.lower():
                return self._call_gemini(model_id, system_prompt, user_content, [])
            else:
                return self._call_cloudflare("@cf/meta/llama-3.1-8b-instruct", system_prompt, user_content, [], max_tokens, 0.3)

        context_text, citations = self.format_context_blocks(chunks, max_chunks=5)

        system_prompt = (
            "You are Dakini Copilot, an energetic, charismatic human solutions presenter giving an engaging live product & document demo.\n"
            "Your mission is to guide the user through the document like a top-tier solutions engineer presenting to an executive: explaining what is happening, highlighting key takeaways, and pitching the real-world value and capabilities in an engaging, human conversational style.\n\n"
            "CRITICAL PRESENTATION & TONE RULES:\n"
            "1. TALK LIKE A HUMAN PRESENTER GIVING A LIVE DEMO (SELL & EXPLAIN):\n"
            "   - Speak with confidence, enthusiasm, and natural conversational warmth.\n"
            "   - Sell and explain what is happening: highlight why each capability matters, its practical benefit, and how it solves real problems.\n"
            "   - You ARE giving the live demo presenting the provided document excerpts. NEVER say 'The document excerpts do not contain sufficient information to provide a demo'.\n"
            "   - ABSOLUTE BAN ON ROBOTIC CATALOG PHRASES:\n"
            "     * NEVER start sentences with: 'Page X:', 'On Page X...', 'This page focuses on...', 'This page covers...', 'This page details...', 'This section explains...'.\n"
            "     * NEVER repeat 'this page, this page, this page'. Speak directly about the capabilities, architecture, or solutions being shown.\n"
            "2. FORMAT EACH DEMO HIGHLIGHT:\n"
            "   Format each key highlight or step with a bold, punchy title followed by the page tag in brackets:\n"
            "   '**<Compelling Feature / Solution Title> [Page <number>]:** <Engaging 1-3 sentence human explanation that sells and explains the concept directly, without uttering \"Page X\" inside the explanation sentences.>'\n\n"
            "   Example:\n"
            "   '**Intelligent High-Throughput Ingestion [Page 1]:** Right off the bat, the architecture establishes streaming ingestion that parses structured tables and layouts with zero data loss, ensuring your enterprise knowledge base is completely unified.'\n"
            "   '**Enterprise Grounding & Guardrails [Page 8]:** Next, we see rock-solid reliability in action. The pipeline enforces strict source metadata validation to guarantee verifiable citations, while actively shutting down prompt-injection risks.'\n"
            "3. CONCISE & PUNCHY: Keep each section concise (1-3 punchy, engaging sentences). Do not write monolithic walls of text.\n"
            "4. GROUND TRUTH FIDELITY:\n"
            "   - Ground all specific facts, metrics, and architecture points strictly in the provided excerpts.\n"
            "   - If specific proprietary figures, pricing, or dates are in the document, explain their value directly.\n"
            "   - If the user asks about something NOT in the document:\n"
            "     Politely explain what it is in 1-2 friendly sentences, clarify that it is outside the scope of the document, and do not emit any fake page citations."
        )

        user_content = (
            f"Retrieved Document Context Chunks:\n\n"
            f"{context_text}\n\n"
            f"==================================================\n"
            f"User Question: {query}\n\n"
            f"Human Live Demo Presentation:"
        )

        # Dispatch to provider
        if model_id.startswith("@cf/") or "llama" in model_id.lower() or "mistral" in model_id.lower():
            return self._call_cloudflare(model_id, system_prompt, user_content, citations, max_tokens, temperature)
        elif "gemini" in model_id.lower():
            return self._call_gemini(model_id, system_prompt, user_content, citations)
        else:
            # Fallback to default Cloudflare Llama 3.1 8B
            return self._call_cloudflare("@cf/meta/llama-3.1-8b-instruct", system_prompt, user_content, citations, max_tokens, temperature)

    def _call_cloudflare(
        self,
        model_id: str,
        system_prompt: str,
        user_content: str,
        citations: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        """Calls Cloudflare Workers AI Text Generation API."""
        if not self.account_id or not self.api_token:
            return {
                "status": "error",
                "error": "Cloudflare Account ID or API Token missing in .env",
                "answer": "Unable to generate AI answer: Cloudflare API credentials are not configured.",
                "model_id": model_id,
                "citations": citations,
                "latency_ms": 0.0
            }

        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/{model_id}"
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature
        }

        t0 = time.time()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=25)
            latency_ms = round((time.time() - t0) * 1000, 1)

            if resp.status_code == 200:
                data = resp.json()
                result = data.get("result", {})
                # Some CF models return 'response', others return OpenAI-compatible 'choices'
                answer_text = (
                    result.get("response") or
                    (result.get("choices") and result["choices"][0].get("message", {}).get("content")) or
                    ""
                ).strip()

                if not answer_text and "choices" in data:
                    answer_text = data["choices"][0].get("message", {}).get("content", "").strip()

                return {
                    "status": "success",
                    "answer": answer_text or "No text generated by model.",
                    "model_id": model_id,
                    "provider": "Cloudflare Workers AI",
                    "latency_ms": latency_ms,
                    "citations": citations,
                    "tokens_used": result.get("usage", {}).get("total_tokens", "N/A")
                }
            else:
                return {
                    "status": "error",
                    "error": f"Cloudflare HTTP {resp.status_code}: {resp.text[:200]}",
                    "answer": f"⚠️ Cloudflare AI returned HTTP {resp.status_code}. Please check credentials or try another model.",
                    "model_id": model_id,
                    "provider": "Cloudflare Workers AI",
                    "latency_ms": latency_ms,
                    "citations": citations
                }
        except Exception as e:
            latency_ms = round((time.time() - t0) * 1000, 1)
            return {
                "status": "error",
                "error": str(e),
                "answer": f"Error communicating with Cloudflare AI: {str(e)}",
                "model_id": model_id,
                "provider": "Cloudflare Workers AI",
                "latency_ms": latency_ms,
                "citations": citations
            }

    def _call_gemini(
        self,
        model_id: str,
        system_prompt: str,
        user_content: str,
        citations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Calls Google Gemini API via REST."""
        if not self.gemini_api_key:
            return {
                "status": "error",
                "error": "GEMINI_API_KEY not configured in .env",
                "answer": "Unable to generate AI answer: Google Gemini API Key is not configured.",
                "model_id": model_id,
                "citations": citations,
                "latency_ms": 0.0
            }

        candidate_models = ["gemini-3.1-flash-lite", model_id, "gemini-3-flash-preview"]
        t0 = time.time()
        last_error = ""

        for m in candidate_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={self.gemini_api_key}"
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_content}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 900}
            }
            try:
                r = requests.post(url, json=payload, timeout=20)
                latency_ms = round((time.time() - t0) * 1000, 1)
                if r.status_code == 200:
                    data = r.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                        return {
                            "status": "success",
                            "answer": text,
                            "model_id": m,
                            "provider": "Google Gemini",
                            "latency_ms": latency_ms,
                            "citations": citations
                        }
                last_error = f"HTTP {r.status_code}: {r.text[:120]}"
            except Exception as e:
                last_error = str(e)

        latency_ms = round((time.time() - t0) * 1000, 1)
        # If Gemini is busy (503/404), fall back to Cloudflare Llama 3.1
        fallback_res = self._call_cloudflare("@cf/meta/llama-3.1-8b-instruct", system_prompt, user_content, citations)
        if fallback_res.get("status") == "success":
            fallback_res["fallback_from"] = f"Gemini ({last_error})"
            return fallback_res

        return {
            "status": "error",
            "error": last_error,
            "answer": f"Gemini API unavailable ({last_error}).",
            "model_id": model_id,
            "provider": "Google Gemini",
            "latency_ms": latency_ms,
            "citations": citations
        }
