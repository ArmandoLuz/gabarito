import statistics
from skimage.measure import label, regionprops
from skimage.morphology import binary_dilation, binary_erosion
import numpy as np
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from matplotlib import pyplot as plt

def binarize(image):
    """
        Binariza uma imagem usando a técnica de otsu.
        
        Params:
            image -> imagem a ser binarizada.

        Returns:
            binary_image -> Imagem binarizada.
    """
    threshold = threshold_otsu(image)
    binary_image = image < threshold

    return binary_image


def preprocessing_segmentation(binary_image):
    """
        Realiza o préprocessameto das segmentações aplicando duas dilatações seguidas de uma erosão, 
        usando um kernel quadrado de 2x2.

        Params:
            binary_image -> Imagem binarizada (segmentação).

        Returns:
            preprocessed_binary_image -> Segmentação préprocessada.
    """
    kernel = np.ones((2, 2), np.uint8)

    dilated_binary_image = binary_dilation(binary_image, footprint = kernel) # Operação de dilatação da area segmentada

    dilated_binary_image = binary_dilation(dilated_binary_image, footprint = kernel) 
    preprocessed_binary_image = binary_erosion(dilated_binary_image, footprint = kernel) # Operação de erosão na area segmentada

    return preprocessed_binary_image 


def calcule_properties(binary_image):
    """
        Calcula as propriedades de regiões em uma imagem binarizada.

        Params:
            binary_image -> Imagem binarizada.

        Returns: 
            properties -> Propiedades de todas as regiões encontradas.
    """
    label_image = label(binary_image)
    properties = regionprops(label_image)

    return properties, label_image

def calcule_min_max_area(areas, aditional_limit_factor = 0.3):
    """
        Calcula os tamanhos mínimos e máximos baseado no valor da moda das areas.

        Params:
            areas -> lista de com valores de área.
            aditional_limit_factor -> Fator de aumento dos limites inferior e superior. 

        Returns:
            min_area -> área mínima.
            max_area -> área máxima.
        
    """
    area_mode = statistics.mode(areas) # Calcula a moda da lista de áreas extraida

    min_area = area_mode - (area_mode * aditional_limit_factor) # Estabelece um limite mínimo e máximo, considerando uma folga de 30% para mais ou para menos.
    max_area = area_mode + (area_mode * aditional_limit_factor)

    return min_area, max_area

def get_coordinares_for_split_image(binary_image):
    """
        Calcula coordenadas para dividir uma imagem sem perdas
    """
    middle = binary_image.shape[0] // 2

    while np.sum(binary_image[middle - 1:middle, :]) > 0:
        middle -= 1

    coordinates = ((0, middle), (middle, binary_image.shape[0]))

    return coordinates

def clean_labeled_region(binary_image, label_image, label_region):
    """
        Elimina uma região baseado em um rótulo.
    """
    binary_image[label_image == label_region] = 0

    return binary_image

def clean_regions_2x_biggest_area_mode(area_mode, binary_image, properties, label_image):
    """
        Elimina as regiões 2 vezes maiores que a moda de tamanho das regiões presentes nas imagens.
        Util para eliminar grades e objetos maiores.
    """
    for prop in properties:
        if prop.bbox_area > (2 * area_mode) or prop.bbox_area < (area_mode - (area_mode / 4)):
            clean_labeled_region(binary_image, label_image, prop.label)

    return binary_image

def filter_regions_based_area_property(binary_image, label_image, properties, aditional_limit_factor = 0.2):
    """
        Filtra as regiões com base em propriedades de area das regiões.

        Params:
            binary_image -> Imagem binarizada a ser filtrada.
            label_image -> Rótulos das regiões da imagem binarizada.
            properties -> propriedades das regiões correspondentes a imagem binarizada.
            aditional_limit_factor -> Fator de aumento dos limites inferior e superior. 
    """
    areas = [prop.bbox_area for prop in properties] # Pega a área da caixa delimitadora de cada região
    min_area, max_area = calcule_min_max_area(areas, aditional_limit_factor)

    for prop in properties:
        #plt.imshow(binary_image[prop.bbox[0]:prop.bbox[2], prop.bbox[1]:prop.bbox[3]])
        #print(f"{10*'-'}\narea: {prop.bbox_area}\nMax: {max_area}")
        #plt.show()
        if prop.bbox_area < min_area or prop.bbox_area > max_area or prop.eccentricity > 0.6: # Verifica se a regiõa não se encaixa nos limiares definidos.
            binary_image = clean_labeled_region(binary_image, label_image, prop.label) # Caso não se encaixe, o valor 0 (preto) é atribuido a essa região.
    
    return binary_image

def filter_regions(binary_image, label_image, properties, aditional_limit_factor = 0.2):

    areas = [prop.bbox_area for prop in properties]
    area_mode = statistics.mode(areas)

    fig, ax = plt.subplots(1, 2, figsize = (15, 15))
    ax[0].imshow(binary_image)
    binary_image = clean_regions_2x_biggest_area_mode(area_mode, binary_image, properties, label_image)
    ax[1].imshow(binary_image)
    plt.show()
    
    return binary_image, area_mode

def clear_noise(image_label):
    """
        Realiza a limpeza de ruídos (regiões de outras questões que podem 
        ter sido recortadas junto com uma determinada questão).

        Params:
            image_label -> Imagem rotulada da questão.

        Returns:
            image_label -> Imagem sem ruídos.
    """
    properties = regionprops(image_label)

    major_area = list(sorted([prop.area_bbox for prop in properties]))[-1]

    for prop in properties:
        if prop.area_bbox < (major_area / 3):
            image_label[image_label == prop.label] = 0

    return image_label

def extract_questions(label_image, area_mode, question_index = 0, aditional_limit_factor = 0.2):
    """
        Extrai recortes das questões e suas alternativas.

        Params:
            label_image -> Rótulos das regiões de uma imagem.
            question_index -> ìndice inicial da questao.
            aditional_limit_factor -> Fator de aumento dos limites inferior e superior. 

        Returns:
            questions -> Ao final das chamadas recursivas, retorna um dicionário contendo todas as imagens de questões.
    """
    questions = {}
    properties = regionprops(label_image)

    if len(properties) > 0:
        min_row, _, max_row, _ = properties[0].bbox # Pega somente as coordenadas do eixo Y.
        
        #min_row = int(min_row - (min_row * aditional_limit_factor)) # Estabelece uma folga de 20%
        max_row = int(max_row + (max_row * aditional_limit_factor))

        min_col = 0
        max_col = label_image.shape[1] # Definide as coordenadas do eixo X como sendo a largura total da imagem.

        #question_cut = clear_noise(label_image[min_row:max_row, min_col:max_col])
        question_cut = label_image[min_row:max_row, min_col:max_col]
        local_region_properties = regionprops(question_cut)
        
        question_cut = clean_regions_2x_biggest_area_mode(area_mode, question_cut, local_region_properties, question_cut)
        
        if np.sum(question_cut) > 0:
            questions[str(question_index)] = question_cut
        else: 
            question_index -= 1
        
        remainign_label_image = label_image[max_row:label_image.shape[0], min_col:max_col] # Exclui a parte extraída da imagem.

        # Combina o resultado atual com os resultados restantes
        remaining_questions = extract_questions(remainign_label_image, area_mode, question_index + 1)
        questions.update(remaining_questions)

    return questions

def question_image_to_lyrics(question_images, confidence_threshold = 0.1):
    """
        Realiza o mapeamento das regiões para questões e alternativas.

        Params:
            question_images -> dicionário contendo o id da questão e a imagem correspondente a ela.
            confidence_threshold -> Estabelece um limiar para considerar um preenchimento de alternativa válido ou não.

        Returns:
            question_lyrics -> Retorna um dicionário contendo o id de cada questão com um vetor informando as alternativas marcadas e não marcadas.
    """
    question_lyrics = {}

    for id, question_label_image in question_images.items():
        question_properties = regionprops(question_label_image)

        # Realiza a ordenação das alternativas baseado no quão próxima cada uma está do lado esquerdo.
        answer_choices_order = [prop.bbox[1] for prop in question_properties]
        sorted_indexes = np.argsort(answer_choices_order)

        # Calcula a área mínima aceitável para considerar uma alternativa como marcada e verifica cada região correspondente a um alternativa.
        question_lyrics[str(int(id) + 1)] = ([question_properties[index].area >= (question_properties[index].area_filled - (question_properties[index].area_filled * confidence_threshold)) for index in sorted_indexes])

    for key, value in question_lyrics.items():
        print((key, value))
        print()

    return question_lyrics

def make_answer_key(question_lyrics):
    """
        Constrói o gabarito a partir de um dicionário contendo cada questão com um vetor informando as alternativas marcadas e não marcadas.

        Params:
            question_lyrics -> Dicionário contendo cada questão com um vetor informando as alternativas marcadas e não marcadas.

        Results:
            answer_key -> Dicionário informando o id da questão e a opção marcada.
    """
    answer_key = {} #Gabarito de fato.

    for id, answer_choices in question_lyrics.items():
        unique_values = np.unique(answer_choices, return_counts = True)

        if len(unique_values[0]) == 1 or sum(answer_choices) > 1: # Caso em que nenhuma alternativa foi marcada ou que todas foram marcadas, ou ainda que há mais de uma marcada.
            answer_key[id] = None # Questão Anulada.
        else:
            index = np.argmax(answer_choices)
            answer_key[id] = chr(97 + index)

    return answer_key

def get_labeled_segmentation(answer_key_column):
    """
        Realiza a segmentação, filtragem, e rotulação das questões do gabarito.

        Params:
            answer_key_column -> Imagem RGB de uma coluna do gabarito.

        Returns:
            filtered_image_labels -> Segmentação filtrada e rotulada das questões do gabarito.
    """
    image_gray = rgb2gray(answer_key_column)
        
    binary_image = binarize(image_gray)
    segmentation_preprocessed = preprocessing_segmentation(binary_image)
    segmentation_properties, label_image = calcule_properties(segmentation_preprocessed)
    
    filtered_segmentation, area_mode = filter_regions(segmentation_preprocessed.copy(), label_image, segmentation_properties)
    filtered_image_labels = label(filtered_segmentation)

    return filtered_image_labels, area_mode

def extract_lyrics(list_answer_keys_columns):
    """
        Extrai respostas de um gabarito.

        Params:
            list_answer_keys_columns -> Lista contendo todas as colunas de um gabarito.

        Returs:
            answer_key -> Dicionário contendo a resposta marcada em cada questão.
    """
    answer_key = {}
    question_index = 0

    for index, answer_key_column in enumerate(list_answer_keys_columns):
        labeled_segmentation, area_mode = get_labeled_segmentation(answer_key_column)

        try:
            questions_cuts = extract_questions(labeled_segmentation, area_mode, question_index)
            question_lyrics = question_image_to_lyrics(questions_cuts)
            current_answer_key = make_answer_key(question_lyrics)
            answer_key.update(current_answer_key)
            question_index = len(answer_key)
        except:
            question_index += len(answer_key)
            print(f"Não foi possível extrair as questões da coluna {index + 1} do gabarito.")

    return answer_key




