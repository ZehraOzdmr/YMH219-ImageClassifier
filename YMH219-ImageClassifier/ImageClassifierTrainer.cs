using System.Diagnostics;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace YMH219_ImageClassifier;

/// <summary>
/// Görüntü sınıflandırma modeli eğitir. Sınıflar iki şekilde okunur:
/// 1) Alt klasör adı = etiket (cats, dogs)
/// 2) Tek klasörde, dosya adının başındaki harfler = etiket (cat.1.jpg, dog.1.jpg)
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

    // ---------------- Veri toplama ----------------

    private static List<ImageData> CollectImages(string datasetFolder, int maxImagesPerClass)
    {
        List<ImageData> images = TryCollect(datasetFolder, maxImagesPerClass);

        // Seçilen klasörde sınıf bulunamadıysa ve içinde 'train' klasörü varsa onu dene
        string trainFolder = Path.Combine(datasetFolder, "train");
        if (CountClasses(images) < 2 && Directory.Exists(trainFolder))
            images = TryCollect(trainFolder, maxImagesPerClass);

        if (CountClasses(images) < 2)
            throw new InvalidOperationException(
                "Seçilen klasörde en az 2 sınıf bulunamadı. Sınıflar alt klasör adlarından " +
                "(cats, dogs) ya da dosya adlarının başındaki harflerden (cat.1.jpg, dog.1.jpg) okunur. " +
                "Resimlerin bulunduğu klasörü (ör. 'train') seçin.");

        return images;
    }

    private static int CountClasses(List<ImageData> images)
    {
        return images.Select(i => i.Label).Distinct().Count();
    }

    private static List<ImageData> TryCollect(string folder, int maxImagesPerClass)
    {
        // 1) Alt klasör = sınıf
        var byFolder = new List<ImageData>();
        foreach (string classFolder in Directory.GetDirectories(folder))
        {
            string label = Path.GetFileName(classFolder);
            List<string> files = PickImages(Directory.GetFiles(classFolder), maxImagesPerClass);
            if (files.Count < 2)
                continue;
            byFolder.AddRange(files.Select(f => new ImageData { ImagePath = f, Label = label }));
        }
        if (CountClasses(byFolder) >= 2)
            return byFolder;

        // 2) Tek klasör: dosya adının başındaki harfler = sınıf
        var byName = new List<ImageData>();
        var groups = Directory.GetFiles(folder)
            .Where(p => IsImageFile(p))
            .GroupBy(p => GetPrefixLabel(p))
            .Where(g => g.Key.Length > 0);

        foreach (IGrouping<string, string> group in groups)
        {
            List<string> files = PickImages(group, maxImagesPerClass);
            if (files.Count < 2)
                continue;
            string label = group.Key;
            byName.AddRange(files.Select(f => new ImageData { ImagePath = f, Label = label }));
        }
        return byName;
    }

    /// <summary>Rastgele sırayla, bozuk olmayan en fazla N resim seçer.</summary>
    private static List<string> PickImages(IEnumerable<string> files, int maxImagesPerClass)
    {
        var random = new Random(1);
        return files
            .Where(p => IsImageFile(p))
            .OrderBy(_ => random.Next())
            .Where(p => IsValidImage(p))
            .Take(maxImagesPerClass)
            .ToList();
    }

    private static bool IsImageFile(string path)
    {
        return ImageExtensions.Contains(Path.GetExtension(path).ToLowerInvariant());
    }

    /// <summary>"cat.12.jpg" -> "cat", "Dog_5.png" -> "dog"</summary>
    private static string GetPrefixLabel(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        return new string(name.TakeWhile(c => char.IsLetter(c)).ToArray()).ToLowerInvariant();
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