# Прогнозування цін на книжки — Streamlit + мікросервіс FastAPI

Автор: Крамар А.О., ФЕІ-46с

Проєкт прогнозує ціну (EUR) вживаних та антикварних книжок на синтетичному датасеті з 20 000 оголошень (41 ознака).
Моделі: `RandomForestRegressor`, XGBoost, LightGBM.

## Архітектура
```
Streamlit UI ──REST──► FastAPI-сервіс ──► ModelService (sklearn Pipeline + joblib)
Jupyter-ноутбук ─REST─┘
```
* **FastAPI** (`api/`) виконує навчання та інференс; UI і ноутбук ніколи не імпортують і не завантажують модель.
* `api/data_gen.py` – синтетичні дані та спільна валідація; `api/model_service.py` – уся ML-логіка; `api/main.py` – лише HTTP-шар.
* Той самий `Pipeline` (імп'ютер медіаною + імп'ютер найчастішим значенням + `OneHotEncoder`, логарифмування цільової змінної) використовується і для навчання, і для інференсу.
* Моделі зберігаються у `models/<algorithm>.joblib`; `models/active.txt` вказує на останню навчену модель (без глобального змінного стану).

## Структура
```
app_ml_rest_api/
├── api/ (main.py, schemas.py, model_service.py, data_gen.py, config.py)
├── streamlit_app/ (app.py, api_client.py)
├── notebooks/book_api_client.ipynb
├── data/  models/  tests/
├── generate_data.py  requirements.txt  .env.example  Dockerfile  docker-compose.yml
```

## Встановлення (усі команди виконуються з кореня проєкту `app_ml_rest_api/`)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # необов'язково
python generate_data.py --rows 20000                    # необов'язково; API також створює дані за потреби
```

## Запуск
```bash
uvicorn api.main:app --reload --port 8000               # термінал 1  (документація: http://localhost:8000/docs)
streamlit run streamlit_app/app.py                      # термінал 2  (http://localhost:8501)
jupyter lab notebooks/book_api_client.ipynb             # термінал 3
pytest                                                  # тести
docker compose up --build                               # альтернатива: API + UI у контейнерах
```
Змінна `API_URL` (за замовчуванням `http://localhost:8000`) задає адресу, за якою UI та ноутбук шукають API.

## Інтерфейс
Вкладки: **Training** (алгоритм, ознаки, розбиття вибірки, гіперпараметри, кнопка «Train Model», метрики MAE/RMSE/R²/MAPE, фактичні vs передбачені значення, залишки, важливість ознак),
**Prediction** (одиничне передбачення + пакетне з CSV), **Analytics** (окремий вибір ознак, агрегація за категоріями, аналіз чутливості, експорт у CSV), **API logs**.
Бічна панель показує завантаження CPU / RAM / GPU хоста з API. Вибір ознак для навчання, для аналітики та вхідні дані для передбачення незалежні одне від одного: модель навчається лише після натискання **Train Model**.

## API
| Ендпоінт | Призначення |
|---|---|
| `GET /health` | статус сервісу, чи є навчена модель |
| `POST /train` | навчання (`model_name`, `features`, `test_size`, `random_state`, `params`) → метрики + метадані |
| `POST /predict`, `POST /predict/batch` | одна / багато книжок → ціна |
| `GET /model/info`, `GET /model/importance` | метадані, ознаки, важливість ознак |
| `GET /models` | алгоритми з параметрами за замовчуванням, список навчених моделей |
| `GET /data/schema`, `GET /data/sample`, `POST /data/generate` | схема датасету / вибірка / перегенерація |
| `POST /analytics/aggregate`, `POST /analytics/sensitivity` | аналітика на тестовій вибірці |
| `GET /system/resources`, `GET /logs` | CPU/RAM/GPU, останні рядки логу сервера |

Коди статусу: 200 OK · 409 немає навченої моделі · 422 некоректні вхідні дані.

```bash
curl localhost:8000/health
curl -X POST localhost:8000/train -H "Content-Type: application/json" \
     -d '{"model_name":"random_forest","params":{"n_estimators":150}}'
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"book":{"genre":"Botany","condition":"fine","pub_year":1910,"city":"Lviv"}}'
```
Пропущені поля заповнюються автоматично (медіаною / найчастішим значенням).

## Генерація цін (коротко)
базова ціна жанру × попит × насичуваний вплив віку × стан × рідкісність (малий наклад) × (перше видання × вік) × (автограф × нагороди)
× суперобкладинка / пошкодження × коефіцієнт міста × лог-нормальний шум. Перегляди та кількість додавань до списку бажань не залежать від ціни (витоку цільової змінної немає); у дані додано ~2% пропусків.
