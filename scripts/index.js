let mobilenet;
let model;
const webcam = new Webcam(document.getElementById("wc"));
const dataset = new RPSDataset();

let categories = [];
let sampleCounts = [];
let categoryTensors = [];

let isPredicting = false;

function checkReadyToTrain() {
  let hasActiveCategories = false;
  let ready = true;
  for (let i = 0; i < categories.length; i++) {
    if (categories[i] !== null) {
      hasActiveCategories = true;
      if (sampleCounts[i] < 35) {
        ready = false;
        break;
      }
    }
  }
  document.getElementById("train").disabled = !(hasActiveCategories && ready);
}

function addCategory() {
  const input = document.getElementById("categoryName");
  const name = input.value.trim();
  if (name === "") return;

  const id = categories.length;
  categories.push(name);
  sampleCounts.push(0);
  categoryTensors[id] = [];

  checkReadyToTrain();

  const container = document.getElementById("categoriesContainer");
  const div = document.createElement("div");

  const btn = document.createElement("button");
  btn.type = "button";
  btn.innerText = "Capture " + name;

  const labelDiv = document.createElement("span");
  labelDiv.innerText = ` ${name} samples: 0`;

  btn.onclick = async () => {
    btn.disabled = true;
    for (let i = 0; i < 35; i++) {
      const act = tf.tidy(() => {
        const img = webcam.capture();
        return mobilenet.predict(img);
      });
      categoryTensors[id].push(tf.keep(act));
      sampleCounts[id]++;
      labelDiv.innerText = ` ${name} samples: ${sampleCounts[id]}`;
      await tf.nextFrame();
      // Add a slight delay to slow down the capture rate (4 seconds / 35 captures ~= 114ms)
      await new Promise((resolve) => setTimeout(resolve, 114));
    }
    btn.disabled = false;
    checkReadyToTrain();
  };

  const deleteBtn = document.createElement("button");
  deleteBtn.innerText = "Delete";
  deleteBtn.onclick = () => {
    categories[id] = null;
    sampleCounts[id] = 0;

    // Cleanup memory
    if (categoryTensors[id]) {
      categoryTensors[id].forEach((t) => t.dispose());
      categoryTensors[id] = [];
    }
    div.remove();
    checkReadyToTrain();
  };

  div.appendChild(btn);
  div.appendChild(deleteBtn);
  div.appendChild(labelDiv);
  container.appendChild(div);

  input.value = "";
}

async function loadMobilenet() {
  const mobilenet = await tf.loadLayersModel(
    "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_1.0_224/model.json",
  );
  const layer = mobilenet.getLayer("conv_pw_13_relu");
  return tf.model({ inputs: mobilenet.inputs, outputs: layer.output });
}

async function train() {
  let hasValidCategory = categories.some((c) => c !== null);
  if (!hasValidCategory) {
    alert("Please add at least one category to train with.");
    return;
  }

  if (dataset.xs) {
    dataset.xs.dispose();
    dataset.xs = null;
  }
  if (dataset.ys) {
    dataset.ys.dispose();
    dataset.ys = null;
  }
  dataset.labels = [];

  for (let i = 0; i < categories.length; i++) {
    if (categories[i] !== null && categoryTensors[i]) {
      categoryTensors[i].forEach((t) => dataset.addExample(t, i));
    }
  }

  dataset.encodeLabels(categories.length);

  // ✅ Model
  model = tf.sequential({
    layers: [
      tf.layers.flatten({
        inputShape: mobilenet.outputs[0].shape.slice(1),
      }),
      tf.layers.dense({
        units: 256,
        activation: "relu",
      }),
      tf.layers.dense({
        units: categories.length,
        activation: "softmax",
      }),
    ],
  });

  // ✅ Optimizer
  const optimizer = tf.train.adam(0.0005);

  // ✅ Compile
  model.compile({
    optimizer: optimizer,
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  let loss = 0;

  await model.fit(dataset.xs, dataset.ys, {
    epochs: 50,
    batchSize: 16,
    shuffle: true,
    callbacks: {
      onBatchEnd: async (batch, logs) => {
        loss = logs.loss.toFixed(5);
        console.log("LOSS: " + loss);
      },
    },
  });
}

async function predict() {
  while (isPredicting) {
    const predictedClass = tf.tidy(() => {
      const img = webcam.capture();
      const activation = mobilenet.predict(img);
      const predictions = model.predict(activation);
      return predictions.as1D().argMax();
    });

    const classId = (await predictedClass.data())[0];
    const predictionText = categories[classId]
      ? "I see " + categories[classId]
      : "Unknown";

    document.getElementById("prediction").innerText = predictionText;

    predictedClass.dispose();
    await tf.nextFrame();
  }
}

async function doTraining() {
  // Disable the train button while training
  document.getElementById("train").disabled = true;
  await train();
  alert("Training Done!");
  // Enable predict and save buttons
  document.getElementById("startPredicting").disabled = false;
  document.getElementById("stopPredicting").disabled = false;
  document.getElementById("saveModel").disabled = false;
}

function startPredicting() {
  if (isPredicting) return;
  isPredicting = true;
  document.getElementById("startPredicting").disabled = true;
  document.getElementById("stopPredicting").disabled = false;
  predict();
}

function stopPredicting() {
  isPredicting = false;
  document.getElementById("startPredicting").disabled = false;
  document.getElementById("stopPredicting").disabled = true;
}

function saveModel() {
  model.save("downloads://my_model");
}

async function init() {
  await webcam.setup();
  mobilenet = await loadMobilenet();

  // Warm up mobilenet
  tf.tidy(() => mobilenet.predict(webcam.capture()));
}

init();
