from src.answer_convert import extract_lyrics
from src.detect_columns import detect_answer_keys_columns

def processing_image_to_answer_lyrics(path):
    """
        Processa a imagem de um gabarito em um dicionário contendo a relação de questão e resposta.

        Params:
            path -> Caminho para a imagem do gabarito.

        Returns:
            lyrics -> Respostas do gabarito.
    """

    columns = detect_answer_keys_columns(path, confidence_threshold = 0.8)
    lyrics = extract_lyrics(columns)

    return lyrics

print(processing_image_to_answer_lyrics("teste/10.jpg"))