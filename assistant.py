"""Консольный помощник по подсчёту букв и арифметике."""
import argparse
import ast
from fractions import Fraction
from getpass import getpass
import json
import operator
import os
from pathlib import Path
import re
from urllib.error import URLError
from urllib.request import Request, urlopen

LETTER = re.compile(r"[А-Яа-яЁё]")
WORD = re.compile(r"[А-Яа-яЁё]{1,60}")
QUOTED = re.compile(r'[«"]([А-Яа-яЁё]+)[»"]')
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.Div: operator.truediv}


def count_letters(word, letter):
    positions = [i for i, char in enumerate(word, 1)
                 if char.casefold() == letter.casefold()]
    return {"count": len(positions), "positions": positions}


def calculate(expression):
    if not re.fullmatch(r"[0-9+*/() \-]{1,70}", expression):
        raise ValueError("Разрешены целые числа, скобки и действия +, −, ×, ÷.")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Поддерживаются только четыре арифметических действия.")

    return {"value": str(evaluate(ast.parse(expression.strip(), mode="eval").body))}


class OpenRouter:
    def __init__(self, model, key):
        self.model = model
        self.key = key

    def reply(self, role, instruction, facts):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": role + ". " + instruction},
                {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
            ],
            "provider": {"data_collection": "deny"},
            "max_tokens": 4096,
        }
        request = Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
        choice = payload["choices"][0]
        answer = choice["message"]["content"]
        if choice.get("finish_reason") != "stop" or not isinstance(answer, str) or not answer.strip():
            raise ValueError("Ответ API неполный")
        answer = answer.strip()
        if self.key in answer:
            raise ValueError("Ответ содержит ключ")
        return answer, payload.get("model", self.model), payload.get("provider")


class Session:
    def __init__(self, path, backend=None):
        self.path = Path(path)
        self.backend = backend
        self.state = {"memory": {}, "turns": []}
        if self.path.exists():
            self.state = json.loads(self.path.read_text("utf-8"))

    def ask(self, query):
        if not query.strip() or len(query) > 400:
            raise ValueError("Введите запрос длиной от 1 до 400 символов.")
        query = query.strip()
        memory = self.state["memory"]
        previous = dict(memory)
        events = []

        def log(sender, recipient, action, **data):
            events.append({"from": sender, "to": recipient, "action": action, **data})

        def role(name, recipient, instruction, facts, local_text):
            if self.backend:
                try:
                    text, model, provider = self.backend.reply(name, instruction, facts)
                    log(name, recipient, "реплика", text=text, mode="live", model=model, provider=provider)
                    return text
                except (URLError, TimeoutError, ValueError, IndexError, KeyError) as error:
                    code = getattr(error, "code", None)
                    log(name, recipient, "ошибка API", error=f"HTTP {code}" if code else type(error).__name__)
            log(name, recipient, "реплика", text=local_text, mode="локальный")
            return local_text

        def finish(answer):
            log("Координатор", "Пользователь", "ответ", text=answer)
            self.state["turns"].append({"input": query, "memory_before": previous, "events": events,
                                        "output": answer, "memory_after": dict(memory)})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n", "utf-8")
            temporary.replace(self.path)
            return answer

        if memory:
            log("Память", "Решатель", "чтение", value=previous)

        expression = query.removeprefix("Посчитай ").strip(" ?").translate(
            str.maketrans({"×": "*", "÷": "/", "−": "-"}))
        if re.fullmatch(r"[0-9+*/() \-]{1,70}", expression):
            try:
                result = calculate(expression)
            except (ArithmeticError, SyntaxError, ValueError):
                return finish("Проверьте выражение. Допустимы целые числа, скобки и четыре арифметических действия.")
            args = {"expression": expression}
            tool = "calculate"
            expected = result["value"]
            def format_answer(value):
                return f"Значение выражения {expression} равно {value}."
        elif "букв" in query.casefold() or (memory and LETTER.fullmatch(query.strip('«»" .!?'))):
            bare = query.strip('«»" .!?')
            if memory and LETTER.fullmatch(bare):
                word, letter = memory["word"], bare
            else:
                tokens = QUOTED.findall(query)
                word = next((token for token in reversed(tokens) if len(token) > 1), "")
                letter = next((token for token in tokens if LETTER.fullmatch(token)), "")
            if not WORD.fullmatch(word):
                return finish("Укажите слово в кавычках, например «колокольчик».")
            if not letter:
                memory.clear()
                memory["word"] = word
                log("Решатель", "Память", "сохранение", value=dict(memory))
                log("Решатель", "Координатор", "уточнение", missing="letter")
                return finish(f"Какую букву в слове «{word}» нужно посчитать?")
            tool = "count_letters"
            args = {"word": word, "letter": letter}
            result = count_letters(**args)
            positions = ", ".join(map(str, result["positions"])) or "нет"
            expected = f'{result["count"]} | {positions}'
            def format_answer(value):
                count, sequence = (part.strip() for part in value.split("|"))
                sequence = ", ".join(part.strip() for part in sequence.split(","))
                return (f"В слове «{word}» для буквы «{letter}» число совпадений — {count}. "
                        f"Позиции — {sequence}.")
        else:
            return finish("Введите арифметическое выражение или вопрос о числе букв в слове.")

        log("Решатель", "Инструмент", "вызов", tool=tool, arguments=args)
        log("Инструмент", "Решатель", "результат", tool=tool, value=result)
        format_hint = ("Верни только число вхождений, затем вертикальную черту и позиции через запятую. "
                       "Если позиций нет, напиши «нет» после черты." if tool == "count_letters"
                       else "Верни только точное значение, целое число или дробь вида 1/2.")
        proposal = role("Решатель", "Проверяющий",
                        "Составь короткий ответ по результату функции. " + format_hint,
                        {"инструмент": tool, "вход": args, "результат": result}, expected)
        same = re.sub(r"\s+", "", proposal) == re.sub(r"\s+", "", expected)
        verdict = role("Проверяющий", "Координатор",
                       "Сверь черновик с результатом функции. "
                       "Ответь ПРИНЯТЬ, если значения совпадают, иначе ИСПРАВИТЬ. Затем укажи причину.",
                       {"черновик": proposal, "инструмент": tool, "вход": args, "результат": result},
                       "ПРИНЯТЬ. Значения совпадают." if same else "ИСПРАВИТЬ. Значения отличаются.")
        accepted = same and bool(re.match(r"^ПРИНЯТЬ\b", verdict, re.IGNORECASE))
        log("Координатор", "Пользователь", "решение",
            decision="черновик принят" if accepted else "ответ восстановлен по результату инструмента")
        memory.clear()
        if tool == "count_letters":
            memory["word"] = word
            log("Решатель", "Память", "сохранение", value=dict(memory))
        return finish(format_answer(proposal if accepted else expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="session.json", help="путь к памяти и журналу")
    parser.add_argument("--model", default="", help="ID бесплатной модели OpenRouter")
    parser.add_argument("--ask", help="один запрос. Без него запускается диалог")
    args = parser.parse_args()
    backend = None
    if args.model:
        if not args.model.endswith(":free"):
            parser.error("Укажите бесплатную модель с окончанием :free.")
        key = os.getenv("OPENROUTER_API_KEY") or getpass("Ключ OpenRouter (скрытый ввод): ").strip()
        if not key:
            parser.error("Ключ пуст.")
        backend = OpenRouter(args.model, key)
    try:
        session = Session(args.session, backend)
        if args.ask is not None:
            print(session.ask(args.ask))
        else:
            print("Учебный помощник. Для выхода введите /выход.")
            while True:
                question = input("Вы: ").strip()
                if question == "/выход":
                    break
                print("Помощник:", session.ask(question))
    except (EOFError, KeyboardInterrupt):
        return
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()


