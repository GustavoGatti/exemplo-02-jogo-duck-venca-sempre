importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

const MODEL_PATH = `yolov5n_web_model/model.json`;
const LABELS_PATH = `yolov5n_web_model/labels.json`;

let _model = null;
let _labels = [];
let INPUT_MODEL_DIMENTIONS = 640;
let CLASS_CONFIDENCE_THRESHOLD = 0.4;


//carrega o modelo e as labels, e faz um "aquecimento" para otimizar a primeira inferência
async function loadModelAndLabels() {
    await tf.ready();

    _labels = await fetch(LABELS_PATH).then(res => res.json());
    _model = await tf.loadGraphModel(MODEL_PATH);

    //aquecimento
    const dummyInput = tf.ones(_model.inputs[0].shape);
    await _model.executeAsync(dummyInput);
    tf.dispose(dummyInput);

    postMessage({ type: 'model-loaded' });
}

/**
 * Pré-processa a imagem para o formato aceito pelo YOLO:
 * - tf.browser.fromPixels(): converte ImageBitmap/ImageData para tensor [H, W, 3]
 * - tf.image.resizeBilinear(): redimensiona para [INPUT_DIM, INPUT_DIM]
 * - .div(255): normaliza os valores para [0, 1]
 * - .expandDims(0): adiciona dimensão batch [1, H, W, 3]
 *
 * Uso de tf.tidy():
 * - Garante que tensores temporários serão descartados automaticamente,
 *   evitando vazamento de memória.
 */

function preprocessImage(input) {
    return tf.tidy(() => {
        const image = tf.browser.fromPixels(input);
        return tf.image
            .resizeBilinear(image, [INPUT_MODEL_DIMENTIONS, INPUT_MODEL_DIMENTIONS])
            .div(255)
            .expandDims(0);
    });
}

//pega o tensor de saída do modelo e extrai os dados relevantes (caixas, scores, classes)
// descartando os tensores intermediários para liberar memória.

async function runInference(tensor) {
    const outputTensor = await _model.executeAsync(tensor);
    tf.dispose(tensor);


    //Assume que as 3 primeras saidas são: [boxes, scores, classes]

    const [boxes, scores, classes] = outputTensor.slice(0, 3);
    const [boxesData, scoresData, classesData] = await Promise.all(
        [
            boxes.data(),
            scores.data(),
            classes.data()
        ]
    );
    outputTensor.forEach(t => tf.dispose(t));
    return { boxes: boxesData, scores: scoresData, classes: classesData };
}

/**
 * Filtra e processa as predições:
 * - Aplica o limiar de confiança (CLASS_THRESHOLD)
 * - Filtra apenas a classe desejada (exemplo: 'kite')
 * - Converte coordenadas normalizadas para pixels reais
 * - Calcula o centro do bounding box
 *
 * Uso de generator (function*):
 * - Permite enviar cada predição assim que processada, sem criar lista intermediária
 */
function * processPredictions({boxes, scores, classes}, width, height) {

    for (let index = 0; index < scores.length; index++) {

        if(scores[index] < CLASS_CONFIDENCE_THRESHOLD) continue; //filtra por confiança

        const label = _labels[classes[index]];

        if(label !== 'kite') continue; //filtra por classe (no caso, só queremos "target")

        let [x1, y1, x2, y2] = boxes.slice(index * 4, (index + 1) * 4);
        //converte coordenadas normalizadas para pixels
        x1 *= width;
        y1 *= height;
        x2 *= width;
        y2 *= height;


        const boxWidth = x2 - x1;
        const boxHeight = y2 - y1;
        const centerX = x1 + boxWidth / 2;
        const centerY = y1 + boxHeight / 2;

        yield { 
            x: centerX,
            y: centerY,
            score: (scores[index] * 100).toFixed(2),

        };
    }

}

loadModelAndLabels()

//roda e executa o modelo toda vez que receber uma imagem do main thread,
//  e envia as predições de volta para o main thread.

self.onmessage = async ({ data }) => {
    if (data.type !== 'predict') return
    if (!_model) return;

    const input = preprocessImage(data.image);
    const { width, height } = data.image;

    const inferenceResults = await runInference(input);
    for(const prediction of processPredictions(inferenceResults, width, height)) {
        
        postMessage({
            type: 'prediction',
            ...prediction
        });
    }

};

console.log('🧠 YOLOv5n Web Worker initialized');
