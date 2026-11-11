# Выбор версий и исключения

**Оставлены** `flibusta_preflight_finalize_v2_fixed.py` вместо ошибочного первого preflight и `generate_flibusta_chunks_v3.py` вместо старого генератора: эти версии реально прошли успешные запуски.

**Отдельно сохранены исправляющие шаги**, не заменённые подтверждённым единым скриптом: `audit_zero_text_fb2.py`, `recount_18_flibusta_books.py`, `audit_invalid_tokens.py`, `overnight_flibusta.py`, `rebuild_flibusta_v2.py`, `promote_flibusta_v2_to_main.py`.

**Не включены** разовые инвентаризационные и исследовательские пробы (`count_flibusta_books.py`, `probe_flibusta_book_metadata.py`, `census_flibusta_metadata_fields.py`, `flibusta_fb2_structure_probe.py`, `report_longest_book_titles.py`), а также ошибочные/заменённые версии `flibusta_preflight_finalize.py`, `generate_flibusta_chunks.py` и `.pyc` из `__pycache__`.

Модуль для передачи пакетов и Ubuntu-эмбеддинга в `scripts.zip` отсутствует: добавлять непроверенные версии в архив нельзя.
