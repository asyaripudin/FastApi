import json

from app.services.rag import answer_question

questions = [
    "Bagaimana prosedur pelaporan gangguan layanan di NusantaraCare?",
    "Bagaimana prosedur pelaporan gangguan layanan di NusantaraCare?",
    "Bagaimana prosedur pelaporan gangguan layanan di NusantaraCare?",
    "Dokumen panduan operasional NusantaraCare versi berapa yang saat ini berlaku?",
    "Berapa gaji bulanan petugas Service Desk NusantaraCare?",
]


for number, question in enumerate(questions, start=1):
    print("\n" + "=" * 70)
    print(f"PENGUJIAN {number}")
    print("=" * 70)

    print("PERTANYAAN:")
    print(question)

    result = answer_question(question)

    print("\nJAWABAN:")
    print(result["answer"])

    print("\nSUMBER KUTIPAN:")
    print(json.dumps(
        result["sources"],
        ensure_ascii=False,
        indent=2
    ))