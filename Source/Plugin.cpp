#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <cmath>
#include <vector>

// Filtro pasabanda simple (SVF) para el modo Vocales
struct Band
{
    float ic1 = 0, ic2 = 0;
    float run (float x, float f, float q, float sr)
    {
        const float g = std::tan (juce::MathConstants<float>::pi * f / sr), k = 1.0f / q;
        const float a1 = 1.0f / (1.0f + g * (g + k)), a2 = g * a1;
        const float v3 = x - ic2, v1 = a1 * ic1 + a2 * v3, v2 = ic2 + a2 * ic1 + g * a2 * v3;
        ic1 = 2.0f * v1 - ic1;
        ic2 = 2.0f * v2 - ic2;
        return v1 * k;
    }
};

class TalkBox : public juce::AudioProcessor
{
    static constexpr int maxOrder = 52;
public:
    TalkBox()
        : AudioProcessor (BusesProperties()
              .withInput  ("Synth",  juce::AudioChannelSet::stereo(), true)
              .withInput  ("Voz",    juce::AudioChannelSet::stereo(), true)
              .withOutput ("Salida", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "P", layout()) {}

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        using F = juce::AudioParameterFloat;
        return {
            std::make_unique<juce::AudioParameterChoice> (juce::ParameterID { "modo", 1 }, "Modo",
                juce::StringArray { "Voz (sidechain)", "Vocales" }, 0),
            std::make_unique<F> (juce::ParameterID { "vocal", 1 }, "Vocal A-E-I-O-U", 0.0f, 4.0f, 0.0f),
            std::make_unique<F> (juce::ParameterID { "claridad", 1 }, "Claridad (consonantes)", 0.0f, 1.0f, 0.3f),
            std::make_unique<F> (juce::ParameterID { "drive", 1 }, "Drive", 1.0f, 8.0f, 1.5f),
            std::make_unique<F> (juce::ParameterID { "mix", 1 }, "Mix", 0.0f, 1.0f, 1.0f),
            std::make_unique<F> (juce::ParameterID { "salida", 1 }, "Salida (dB)", -24.0f, 24.0f, 0.0f) };
    }

    void prepareToPlay (double rate, int) override
    {
        sr = (float) rate;
        order = juce::jlimit (16, maxOrder, (int) (sr / 1000.0f) + 4);
        size = (int) (sr * 0.023f);
        hop = size / 4;
        ring.assign ((size_t) size, 0.0f);
        frame.assign ((size_t) size, 0.0f);
        pos = count = 0;
        k.fill (0); target.fill (0); state = {};
        gain = targetGain = carrierPower = prevVoice = hp = 0;
        bands = {};
        vowel = params.getRawParameterValue ("vocal")->load();
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        const auto side = l.getChannelSet (true, 1);
        return l.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
            && (side.isDisabled() || side == juce::AudioChannelSet::mono() || side == juce::AudioChannelSet::stereo());
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        auto main = getBusBuffer (buffer, true, 0);
        auto side = getBusBuffer (buffer, true, 1);
        auto get = [this] (const char* id) { return params.getRawParameterValue (id)->load(); };

        const bool vowels = get ("modo") > 0.5f;
        const float clarity = get ("claridad"), drive = get ("drive"), mix = get ("mix");
        const float out = juce::Decibels::decibelsToGain (get ("salida"));
        const float vowelTarget = get ("vocal");

        // formantes de A E I O U (Hz)
        static constexpr float F[5][3] = { { 800, 1200, 2600 }, { 450, 2000, 2700 }, { 300, 2300, 3100 },
                                           { 500,  900, 2500 }, { 350,  700, 2400 } };

        for (int i = 0; i < buffer.getNumSamples(); ++i)
        {
            const float dryL = main.getSample (0, i), dryR = main.getSample (1, i);
            const float carrier = 0.5f * (dryL + dryR);

            float voice = 0;
            for (int c = 0; c < side.getNumChannels(); ++c)
                voice += side.getSample (c, i) / (float) side.getNumChannels();

            // pre-énfasis: deja las formantes y saca la inclinación de la voz
            const float emph = voice - 0.95f * prevVoice;
            prevVoice = voice;

            ring[(size_t) pos] = emph;
            pos = (pos + 1) % size;
            if (++count >= hop) { count = 0; analyse(); }

            float wet = 0;
            if (vowels)
            {
                vowel += 0.001f * (vowelTarget - vowel);
                const int a = juce::jlimit (0, 3, (int) vowel);
                const float t = vowel - (float) a;
                const float level[3] = { 1.0f, 0.7f, 0.35f };
                for (int b = 0; b < 3; ++b)
                    wet += level[b] * bands[(size_t) b].run (carrier, F[a][b] + t * (F[a + 1][b] - F[a][b]), 9.0f, sr);
                wet *= 3.0f;
            }
            else
            {
                carrierPower += 0.002f * (carrier * carrier - carrierPower);
                gain += 0.005f * (targetGain - gain);

                // synth normalizado -> filtro "boca" (lattice todo-polos, estable con |k| < 1)
                float x = carrier * gain / std::sqrt (carrierPower + 1.0e-4f);
                for (int m = order - 1; m >= 0; --m)
                {
                    k[(size_t) m] += 0.005f * (target[(size_t) m] - k[(size_t) m]);
                    x -= k[(size_t) m] * state[(size_t) m];
                    state[(size_t) m + 1] = state[(size_t) m] + k[(size_t) m] * x;
                }
                state[0] = x;
                wet = x * 2.0f;

                // agudos de la voz para que se entiendan las S, T, CH
                hp = 0.6f * (hp + emph - hpIn);
                hpIn = emph;
                wet += hp * clarity * 1.5f;
            }

            wet = std::tanh (wet * drive) / std::sqrt (drive);
            main.setSample (0, i, (wet * mix + dryL * (1.0f - mix)) * out);
            main.setSample (1, i, (wet * mix + dryR * (1.0f - mix)) * out);
        }
    }

    // LPC: autocorrelación + Levinson-Durbin
    void analyse()
    {
        for (int i = 0; i < size; ++i)
        {
            const float w = 0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * (float) i / (float) (size - 1));
            frame[(size_t) i] = w * ring[(size_t) ((pos + i) % size)];
        }

        std::array<double, maxOrder + 1> r {}, a {}, prev {};
        for (int lag = 0; lag <= order; ++lag)
            for (int i = lag; i < size; ++i)
                r[(size_t) lag] += (double) frame[(size_t) i] * frame[(size_t) (i - lag)];

        // silencio: se cierra la boca
        if (r[0] / size < 1.0e-8) { targetGain = 0; return; }

        double err = r[0] * 1.0001;
        a[0] = 1.0;
        for (int m = 1; m <= order; ++m)
        {
            double acc = r[(size_t) m];
            for (int j = 1; j < m; ++j)
                acc += a[(size_t) j] * r[(size_t) (m - j)];

            const double km = juce::jlimit (-0.995, 0.995, -acc / err);
            prev = a;
            for (int j = 1; j < m; ++j)
                a[(size_t) j] = prev[(size_t) j] + km * prev[(size_t) (m - j)];
            a[(size_t) m] = km;
            target[(size_t) (m - 1)] = (float) km;
            err *= 1.0 - km * km;
        }
        // 0.375 = potencia media de la ventana Hann
        targetGain = (float) std::sqrt (err / (0.375 * size));
    }

    juce::AudioProcessorEditor* createEditor() override { return new juce::GenericAudioProcessorEditor (*this); }
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "TalkBox"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.1; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& data) override
    {
        if (auto xml = params.copyState().createXml())
            copyXmlToBinary (*xml, data);
    }
    void setStateInformation (const void* data, int bytes) override
    {
        if (auto xml = getXmlFromBinary (data, bytes))
            params.replaceState (juce::ValueTree::fromXml (*xml));
    }

private:
    juce::AudioProcessorValueTreeState params;
    float sr = 44100, gain = 0, targetGain = 0, carrierPower = 0, prevVoice = 0, hp = 0, hpIn = 0, vowel = 0;
    int order = 48, size = 1014, hop = 253, pos = 0, count = 0;
    std::vector<float> ring, frame;
    std::array<float, maxOrder> k {}, target {};
    std::array<float, maxOrder + 1> state {};
    std::array<Band, 3> bands {};
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new TalkBox(); }
