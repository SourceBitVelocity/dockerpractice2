import csv
import io
import os
from collections import Counter

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import APIConnectionError, APIStatusError, OpenAI
from pydantic import BaseModel

app = FastAPI(title="CSV Scanner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
MAX_FILE_SIZE = 5 * 1024 * 1024


def scan_csv(text: str) -> dict:
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if rows and rows[-1] == []:
        rows.pop()

    headers = rows[0] if rows else []
    data_rows = rows[1:] if rows else []
    duplicate_headers = [
        name for name, count in Counter(headers).items() if count > 1
    ]
    duplicate_rows = sum(
        count - 1
        for count in Counter(map(tuple, data_rows)).values()
        if count > 1
    )
    wrong_field_rows = [
        index + 2
        for index, row in enumerate(data_rows)
        if len(row) != len(headers)
    ]
    empty_cells = sum(cell.strip() == "" for row in rows for cell in row)

    return {
        "delimiter": delimiter,
        "row_count": len(data_rows),
        "column_count": len(headers),
        "empty_cells": empty_cells,
        "duplicate_headers": duplicate_headers,
        "duplicate_header_count": len(duplicate_headers),
        "duplicate_rows": duplicate_rows,
        "wrong_field_rows": wrong_field_rows,
        "wrong_field_row_count": len(wrong_field_rows),
    }


class Report(BaseModel):
    report: dict


@app.post("/api/scan")
async def scan_file(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Загрузите файл с расширением .csv.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Размер CSV-файла не должен превышать 5 МБ.",
        )

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(
            status_code=400,
            detail="Не удалось прочитать файл: используйте кодировку UTF-8.",
        ) from error

    try:
        return scan_csv(text)
    except csv.Error as error:
        raise HTTPException(
            status_code=400,
            detail="Не удалось разобрать CSV-файл.",
        ) from error


@app.post("/api/explain")
async def explain_report(payload: Report) -> dict:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Не задан OPENAI_API_KEY. Добавьте ключ в файл .env.",
        )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL", "https://tokenplan.su/v1"),
        )
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-6-astra"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Объясни отчёт проверки CSV простым русским языком. "
                        "Кратко расскажи, что означают показатели и на что "
                        "обратить внимание."
                    ),
                },
                {"role": "user", "content": str(payload.report)},
            ],
        )
        return {
            "explanation": (
                response.choices[0].message.content
                or "Не удалось получить объяснение."
            )
        }
    except APIStatusError as error:
        details = {
            401: "Сервис отклонил API-ключ (401). Проверьте ключ в файле .env.",
            404: (
                "Модель или адрес API не найдены (404). Проверьте "
                "OPENAI_MODEL и OPENAI_BASE_URL."
            ),
            429: (
                "Сервис ограничил запрос (429). "
                "Проверьте лимит и баланс ключа."
            ),
        }
        detail = details.get(
            error.status_code,
            f"Сервис API вернул ошибку {error.status_code}. "
            "Проверьте настройки ключа и модели.",
        )
        raise HTTPException(status_code=502, detail=detail) from error
    except APIConnectionError as error:
        raise HTTPException(
            status_code=502,
            detail=(
                "Не удалось подключиться к сервису API. Проверьте адрес "
                "и интернет-соединение."
            ),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=(
                "Не удалось получить объяснение от API. Проверьте настройки "
                "и повторите попытку."
            ),
        ) from error
