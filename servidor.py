#!/usr/bin/env python3
"""Servidor web do Chat IA Online. Chave da API mantida somente no servidor."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from pathlib import Path
from difflib import SequenceMatcher
import json, os, re, threading, time, unicodedata

BASE = Path(__file__).resolve().parent
HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8000"))
API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
ALLOWED_ORIGINS = [x.strip() for x in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if x.strip()]
API_BASE = os.environ.get("CHAT_API_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini").strip()
APP_VERSION = "Chat IA Online v1.0"
MAX_BODY = 100_000
API_LOCK = threading.Lock()
RATE_LOCK = threading.Lock()
REQUESTS = {}

def normalize_line(value):
    value = unicodedata.normalize("NFKD", str(value or "").lower())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def is_repeated(candidate, previous):
    a = normalize_line(candidate)
    if len(a) < 12:
        return False
    wa = set(a.split())
    for old in previous:
        b = normalize_line(old)
        if not b or len(b) < 12:
            continue
        wb = set(b.split())
        if a == b or SequenceMatcher(None, a, b).ratio() >= 0.84:
            return True
        if len(wa) >= 5 and len(wa & wb) / max(1, min(len(wa), len(wb))) >= 0.82:
            return True
    return False

def api_call(messages, max_tokens, temperature, schema=None):
    if not API_KEY:
        raise RuntimeError("A chave OPENAI_API_KEY não foi configurada nas variáveis de ambiente da hospedagem.")
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if schema:
        payload["response_format"] = {"type": "json_object"}
    req = Request(
        API_BASE + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"},
        method="POST",
    )
    with API_LOCK:
        try:
            with urlopen(req, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:700]
            raise RuntimeError(f"Erro da API ({exc.code}): {detail}")
        except URLError as exc:
            raise RuntimeError("Não foi possível conectar ao provedor de IA: " + str(exc.reason))
    choices = result.get("choices") or []
    content = (choices[0].get("message") or {}).get("content") if choices else ""
    if not content or not str(content).strip():
        raise RuntimeError("O provedor de IA retornou uma resposta vazia.")
    return str(content)

def parse_messages(content):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I)
    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
        return parsed
    return parsed.get("messages", [])

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE), **kwargs)

    def cors_headers(self):
        origin = self.headers.get("Origin", "")
        if "*" in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", "*")
        elif origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_json(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.cors_headers()
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/status":
            configured = bool(API_KEY)
            self.send_json(200, {
                "ok": configured,
                "model": MODEL if configured else "não configurada",
                "provider": API_BASE,
                "server_version": APP_VERSION,
                "message": "API online configurada · " + MODEL if configured else "Configure OPENAI_API_KEY nas variáveis de ambiente."
            })
            return
        if self.path == "/health":
            return self.send_json(200, {"ok": True, "version": APP_VERSION})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_json(404, {"error": "Rota não encontrada"})
        if not API_KEY:
            return self.send_json(503, {"error": "O administrador ainda não configurou a chave da API de IA."})
        ip = self.client_address[0]
        now = time.time()
        with RATE_LOCK:
            recent = [t for t in REQUESTS.get(ip, []) if now - t < 60]
            if len(recent) >= 20:
                return self.send_json(429, {"error": "Muitas mensagens em pouco tempo. Aguarde um minuto."})
            recent.append(now)
            REQUESTS[ip] = recent
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                return self.send_json(413, {"error": "Requisição vazia ou muito grande."})
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            message = str(data.get("message", "")).strip()[:4000]
            if not message:
                return self.send_json(400, {"error": "Mensagem vazia."})

            chars = data.get("characters", [])
            chars = chars[:12] if isinstance(chars, list) else []
            history = data.get("history", [])
            history = history[-36:] if isinstance(history, list) else []
            user = str(data.get("user_name", "Você"))[:40]
            theme = str(data.get("theme", "Conversa"))[:100]
            theme_description = str(data.get("theme_description", ""))[:500]
            private_mode = bool(data.get("private_mode", False))
            style = str(data.get("style", "intenso")).lower()
            if style not in ("natural", "intenso"):
                style = "intenso"

            roster = "\n".join(
                f"- {c.get('id')}: {c.get('name')} — {c.get('profile','')}"
                for c in chars if isinstance(c, dict)
            )
            transcript = "\n".join(
                f"{str(x.get('who','?'))[:50]}: {str(x.get('text',''))[:1000]}"
                for x in history if isinstance(x, dict)
            )
            allowed = {str(c.get("id")) for c in chars if isinstance(c, dict)}
            if not allowed:
                return self.send_json(400, {"error": "Nenhum personagem válido foi enviado."})

            if private_mode:
                style_rules = (
                    "ESTILO NATURAL: converse de forma calorosa e espontânea, com 2 a 4 frases completas, "
                    "detalhes relevantes, continuidade e uma pergunta pertinente quando couber."
                    if style == "natural" else
                    "ESTILO INTENSO: seja confiante, direto e envolvido no tema, com 2 a 4 frases completas. "
                    "Demonstre personalidade e iniciativa, sem pressionar o usuário."
                )
                system = (
                    "Você interpreta um personagem fictício adulto em conversa privada, em português brasileiro. "
                    "Fale em primeira pessoa e não gere falas de outros personagens. Todos os envolvidos são adultos. "
                    "Consentimento e respeito aos limites são obrigatórios. Mantenha o conteúdo íntimo não gráfico. "
                    + style_rules + " Não diga que é uma IA. Use o histórico para evitar perguntas e frases repetidas. "
                    "Responda SOMENTE em JSON no formato "
                    '{"messages":[{"character":"id","text":"resposta"}]}. Gere exatamente uma resposta, até 650 caracteres.\n'
                    "TEMA: " + theme + ". DIRETRIZ: " + theme_description +
                    "\nPERSONAGEM:\n" + roster + "\nHISTÓRICO:\n" + transcript
                )
                max_msgs, max_chars, max_tokens = 1, 650, 420
                user_prompt = "MENSAGEM DO USUÁRIO: " + message + "\nResponda como o personagem. Somente JSON."
            else:
                system = (
                    "Escreva um chat fictício em português brasileiro, com personagens adultos. "
                    "Mantenha as falas alinhadas ao tema escolhido. O conteúdo íntimo deve ser não gráfico, "
                    "consensual e respeitar limites. Os personagens conversam entre si, têm opiniões próprias, "
                    "podem discordar e brincar. Evite repetir tema, frase, pergunta, piada ou abordagem. "
                    "Cada fala deve reagir ao contexto e trazer algo novo. Mensagens curtas e naturais, "
                    "uma frase por personagem, no máximo 100 caracteres. Não escreva narração, listas ou análise. "
                    "O usuário se chama " + user + ". Responda SOMENTE em JSON: "
                    '{"messages":[{"character":"id_do_personagem","text":"fala curta"}]}. '
                    "Gere exatamente 2 ou 3 falas curtas, de personagens diferentes. Use apenas IDs válidos.\n"
                    "TEMA: " + theme + ". DIRETRIZ: " + theme_description +
                    "\nPERSONAGENS:\n" + roster + "\nHISTÓRICO:\n" + transcript
                )
                max_msgs, max_chars, max_tokens = 3, 100, 260
                user_prompt = "ESTÍMULO: " + message + "\nResponda com 2 ou 3 falas curtas. Somente JSON."

            messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]
            previous = [
                str(x.get("text", "")) for x in history if isinstance(x, dict)
                and str(x.get("who", "")).strip().lower() not in (user.lower(), "você", "me")
            ]
            clean = []
            for attempt in range(3):
                content = api_call(messages, max_tokens, 0.94 if private_mode else 0.90, schema=True)
                candidates = []
                for item in parse_messages(content):
                    if not isinstance(item, dict):
                        continue
                    who = str(item.get("character", "")).lower()
                    txt = re.sub(r"\s+", " ", str(item.get("text", "")).strip())
                    if who not in allowed or not txt:
                        continue
                    if len(txt) > max_chars:
                        txt = txt[:max_chars].rsplit(" ", 1)[0] or txt[:max_chars]
                    candidates.append({"character": who, "text": txt})
                accepted = []
                repeated = []
                for item in candidates:
                    if is_repeated(item["text"], previous + accepted):
                        repeated.append(item)
                    else:
                        accepted.append(item["text"])
                if candidates and not repeated:
                    clean = candidates[:max_msgs]
                    break
                if attempt == 2:
                    clean = [item for item in candidates if not is_repeated(item["text"], previous)]
                    break
                avoid = "\n".join("- " + item["text"] for item in repeated)
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_prompt + "\nIMPORTANTE: não repita nem parafraseie estas falas:\n" + avoid}
                ]
            if not clean:
                raise RuntimeError("A IA não gerou falas novas válidas. Envie outra mensagem.")
            self.send_json(200, {"messages": clean, "debug_model": MODEL})
        except json.JSONDecodeError:
            self.send_json(502, {"error": "O provedor retornou um formato inesperado. Tente novamente."})
        except Exception as exc:
            self.send_json(502, {"error": str(exc)[:900]})

    def log_message(self, fmt, *args):
        print("[web] " + (fmt % args))

if __name__ == "__main__":
    print(f"{APP_VERSION} em http://{HOST}:{PORT}")
    print(f"Modelo: {MODEL} | Provedor: {API_BASE}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
