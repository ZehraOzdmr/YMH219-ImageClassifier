using System.Diagnostics;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace YMH219_ImageClassifier;

/// <summary>
/// Klasör yapısından (klasör adı = etiket) görüntü sınıflandırma modeli eğitir.
/// Yöntem: ResNet18 ile özellik çıkarma (transfer öğrenme) + LbfgsMaximumEntropy sınıflandırıcı.
/// </summary>
public class ImageClassifierTrainer
{
    private static readonly string[] ImageExtensions = { ".jpg", ".jpeg", ".png", ".bmp" };

    private readonly MLContext _mlContext = new MLContext(seed: 1);

    public TrainingReport Train(string datasetFolder, string modelPath,
                                int maxImagesPerClass = 500, IProgress<string>? progress = null)
    {
        if (string.IsNullOrWhiteSpace(datasetFolder) || !Directory.Exists(datasetFolder))
            throw new DirectoryNotFoundException("Veri seti klasörü bulunamadı.");
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model kayıt yolu boş olamaz.", nameof(modelPath));

        maxImagesPerClass = Math.Max(10, maxImagesPerClass);
        var stopwatch = Stopwatch.StartNew();

        progress?.Report("Görüntüler taranıyor ve kontrol ediliyor...");
        List<ImageData> images = CollectImages(datasetFolder, maxImagesPerClass);
        List<string> classNames = images.Select(i => i.Label).Distinct().OrderBy(n => n).ToList();

        IDataView data = _mlContext.Data.LoadFromEnumerable(images);
        var split = _mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 1);

        int trainCount = _mlContext.Data.CreateEnumerable<ImageData>(split.TrainSet, reuseRowObject: false).Count();
        int testCount = _mlContext.Data.CreateEnumerable<ImageData>(split.TestSet, reuseRowObject: false).Count();

        progress?.Report($"{classNames.Count} sınıf, {images.Count} görüntü bulundu. " +
                         "Model eğitiliyor (CPU, birkaç dakika sürebilir)...");

        var featurizer = _mlContext.Transforms.Conversion.MapValueToKey("LabelKey", "Label")
            .Append(_mlContext.Transforms.LoadImages("Image", null, nameof(ImageData.ImagePath)))
            .Append(_mlContext.Transforms.ResizeImages(outputColumnName: "ImageResized", imageWidth: 224, imageHeight: 224, inputColumnName: "Image"))
            .Append(_mlContext.Transforms.ExtractPixels("Pixels", "ImageResized"))
            .Append(_mlContext.Transforms.DnnFeaturizeImage("Features",
                m => m.ModelSelector.ResNet18(_mlContext, m.OutputColumn, m.InputColumn), "Pixels"))
            .Append(_mlContext.Transforms.DropColumns("Image", "ImageResized", "Pixels"));

        var trainingPipeline = featurizer
            .AppendCacheCheckpoint(_mlContext)
            .Append(_mlContext.MulticlassClassification.Trainers.LbfgsMaximumEntropy("LabelKey", "Features"))
            .Append(_mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabelText", "PredictedLabel"));

        ITransformer model = trainingPipeline.Fit(split.TrainSet);

        progress?.Report("Doğruluk, test verisiyle hesaplanıyor...");
        IDataView predictions = model.Transform(split.TestSet);
        var metrics = _mlContext.MulticlassClassification.Evaluate(
            predictions,
            labelColumnName: "LabelKey",
            scoreColumnName: "Score",
            predictedLabelColumnName: "PredictedLabel");

        progress?.Report("Model dosyaya kaydediliyor...");
        string fullPath = Path.GetFullPath(modelPath);
        string? folder = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(folder))
            Directory.CreateDirectory(folder);
        _mlContext.Model.Save(model, data.Schema, fullPath);

        stopwatch.Stop();
        return new TrainingReport(classNames.Count, images.Count, trainCount, testCount,
                                  metrics.MicroAccuracy, metrics.LogLoss, stopwatch.Elapsed,
                                  fullPath, classNames);
    }

    /// <summary>Her alt klasörü bir sınıf sayar; bozuk resimleri eler.</summary>
    private static List<ImageData> CollectImages(string datasetFolder, int maxImagesPerClass)
    {
        var random = new Random(1);
        var images = new List<ImageData>();
        int classCount = 0;

        foreach (string classFolder in Directory.GetDirectories(datasetFolder))
        {
            string label = Path.GetFileName(classFolder);

            List<string> files = Directory.GetFiles(classFolder)
                .Where(f => ImageExtensions.Contains(Path.GetExtension(f).ToLowerInvariant()))
                .OrderBy(_ => random.Next())
                .Where(IsValidImage)
                .Take(maxImagesPerClass)
                .ToList();

            if (files.Count < 2)
                continue; // içinde resim olmayan klasörleri (ör. üst klasör) atla

            images.AddRange(files.Select(f => new ImageData { ImagePath = f, Label = label }));
            classCount++;
        }

        if (classCount < 2)
            throw new InvalidOperationException(
                "Seçilen klasörde, içinde resim olan en az 2 alt klasör (sınıf) bulunamadı. " +
                "Kedi ve köpek klasörlerinin bulunduğu klasörü (ör. 'train') seçin.");

        return images;
    }

    private static bool IsValidImage(string path)
    {
        try
        {
            using FileStream stream = File.OpenRead(path);
            using System.Drawing.Image image = System.Drawing.Image.FromStream(stream, false, true);
            return image.Width > 0 && image.Height > 0;
        }
        catch
        {
            return false;
        }
    }
}