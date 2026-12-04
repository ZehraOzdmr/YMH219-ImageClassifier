using Microsoft.ML;
using Microsoft.ML.Data;

namespace YMH219_ImageClassifier;

/// <summary>Kayıtlı modeli yükler ve seçilen görüntüyü sınıflandırır.</summary>
public class ImageClassifierService : IDisposable
{
    private readonly MLContext _mlContext = new MLContext(seed: 1);
    private PredictionEngine<ImageData, ImagePrediction>? _engine;

    public bool IsModelLoaded => _engine != null;
    public string ModelPath { get; private set; } = string.Empty;
    public IReadOnlyList<string> ClassNames { get; private set; } = Array.Empty<string>();

    public void LoadModel(string modelPath)
    {
        if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath))
            throw new FileNotFoundException(
                "Model dosyası bulunamadı. Önce 'Model Eğit' ile bir model oluşturun.", modelPath);

        try
        {
            ITransformer model = _mlContext.Model.Load(modelPath, out _);
            var engine = _mlContext.Model.CreatePredictionEngine<ImageData, ImagePrediction>(model);

            _engine?.Dispose();
            _engine = engine;
            ClassNames = ReadClassNames(engine.OutputSchema);
            ModelPath = modelPath;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException("Model dosyası okunamadı veya bozuk: " + ex.Message, ex);
        }
    }

    public ClassificationResult Predict(string imagePath)
    {
        if (_engine == null)
            throw new InvalidOperationException("Önce bir model eğitin veya yükleyin.");
        if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath))
            throw new FileNotFoundException("Görüntü dosyası bulunamadı.", imagePath);

        ImagePrediction prediction;
        try
        {
            prediction = _engine.Predict(new ImageData { ImagePath = imagePath });
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException("Görüntü okunamadı veya geçerli bir resim değil: " + ex.Message, ex);
        }

        var scores = new List<ClassScore>();
        for (int i = 0; i < prediction.Score.Length; i++)
        {
            string name = i < ClassNames.Count ? ClassNames[i] : $"Sınıf {i}";
            scores.Add(new ClassScore(name, prediction.Score[i]));
        }

        if (scores.Count == 0)
            throw new InvalidOperationException("Model bir sonuç üretemedi.");

        scores = scores.OrderByDescending(s => s.Probability).ToList();
        return new ClassificationResult(prediction.PredictedLabelText, scores[0].Probability, scores);
    }

    /// <summary>Sınıf adlarını modelin çıktı şemasından okur.</summary>
    private static string[] ReadClassNames(DataViewSchema schema)
    {
        try
        {
            VBuffer<ReadOnlyMemory<char>> slotNames = default;
            schema["Score"].Annotations.GetValue("SlotNames", ref slotNames);
            return slotNames.DenseValues().Select(name => name.ToString()).ToArray();
        }
        catch
        {
            return Array.Empty<string>();
        }
    }

    public void Dispose()
    {
        _engine?.Dispose();
        _engine = null;
    }
}