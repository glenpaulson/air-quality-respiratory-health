import Figure, { Lightbox } from "../components/Figure";
import { useLightbox } from "../lib/useLightbox";

const KEY_NUMBERS = [
  ["29 points", "The gap in average AQI between the cleanest cities, Miami and Wichita and the dirtiest, Los Angeles and Riverside."],
  ["3 weeks", "How long the average city spent above 100 on the AQI over the year. Every one of the fifty had at least one day."],
  ["5 times", "How much more likely a bad air day was when it was hot, calm and dry all at once compared to any other day."],
  ["7 in 10", "How many bad air days a warning built only from the weather, the season and the city could catch."],
];

const Conclusions = () => {
  const { active, open, close } = useLightbox();

  return (
    <div className="bg-[#EBEBEB] min-h-screen pt-32 pb-24 px-6 text-[#1a1a1a]">
      <div className="max-w-6xl mx-auto">
        {/* ---------------------------------------------------------------- header */}
        <header className="mb-14">
          <p className="text-sm font-bold uppercase tracking-widest text-gray-500 mb-3">What it all adds up to</p>
          <h1 className="text-4xl md:text-5xl font-medium tracking-tight mb-6">Conclusions</h1>
          <p className="text-xl text-gray-600 leading-relaxed max-w-3xl">
            What a full year of daily air readings from fifty US cities says about where and when the air gets bad
            and what that means for people who already have trouble breathing.
          </p>
        </header>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-20">
          {KEY_NUMBERS.map((k) => (
            <div key={k[0]} className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-3xl font-medium mb-3 text-blue-700">{k[0]}</p>
              <p className="text-gray-600 text-sm leading-relaxed">{k[1]}</p>
            </div>
          ))}
        </div>

        {/* ---------------------------------------------------------------- where */}
        <section className="mb-20">
          <h2 className="text-3xl md:text-4xl font-medium tracking-tight mb-8 border-b border-gray-300 pb-4">
            Where the air is worst
          </h2>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start">
            <p className="text-gray-700 text-lg leading-relaxed text-justify hyphens-auto">
              Air quality is pretty different from one city to the next. Over a full year Miami and Wichita averaged an
              AQI of about 50 which is right on the edge between Good and Moderate while Los Angeles and Riverside
              averaged about 79. That gap of about 29 points does not sound like a lot but over a whole year it really
              adds up. Miami had 216 Good
              days and Los Angeles had one. Riverside spent 84 days above 100, the point where people with asthma are
              told to be careful and Wichita spent one. The average city spent about three weeks of the year in that
              range and every single one of the fifty cities had at least one of those days. And the worst cities are
              not random. They are mostly big coastal metros and cities sitting in basins in the West like Los
              Angeles, Riverside, Salt Lake City and Fresno, along with the crowded East Coast stretch from New York
              down to Washington. Even when the cities were grouped using nothing but their pollution the groups still
              lined up with regions of the map. So where someone lives basically decides a big part of how often the
              air turns bad before the weather even comes into it.
            </p>
            <Figure
              file="images/eda/06_city_ranking.png"
              title="All fifty cities ranked by their average AQI"
              caption="Each bar is one city's average daily AQI over the whole year. Los Angeles and Riverside are at the top at
              about 79 and Miami and Wichita at the bottom at about 50. Most cities sit somewhere between 55 and 65, which is
              Moderate on most days."
              onZoom={open}
            />
          </div>
        </section>

        {/* ---------------------------------------------------------------- when */}
        <section className="mb-20">
          <h2 className="text-3xl md:text-4xl font-medium tracking-tight mb-8 border-b border-gray-300 pb-4">
            When it turns bad
          </h2>
          <p className="text-gray-700 text-lg leading-relaxed text-justify hyphens-auto mb-10">
            The time of year matters almost as much as the place. Summer was the worst season, with about one day in ten
            going above 100 against about one in thirty in winter. July was the single worst month and November the
            cleanest. But summer and winter go bad in different ways. In summer the problem is ozone which does not
            come out of a exhaust pipe, it forms when strong sunlight hits exhaust fumes so it builds up on hot
            bright afternoons. In winter the problem is soot since cold still air traps the smoke from engines,
            furnaces and fireplaces close to the ground. Those two kinds of pollution
            actually move in opposite directions over the year, which is why no season is clean everywhere. On top of
            the seasons there are sudden episodes where a whole region goes bad at once. In the middle of July 2026 the
            cities around the Great Lakes and the Northeast all saw soot climb to between 8 and 11 times their normal
            level on the same day while the West stayed normal. That looks a lot like smoke drifting in from somewhere
            far away. Which is exactly the kind of day the weather on its own cannot explain.
          </p>
          <Figure
            file="images/eda/11_city_month_heatmap.png"
            title="Every city, month by month"
            caption="Each row is a city and each column a month, lighter means worse air. The bright band in July runs across a
            lot of the eastern and midwestern cities at once, while Los Angeles and Riverside stay high for most of the year
            and the cleanest cities stay dark almost the whole way across."
            onZoom={open}
          />
        </section>

        {/* ---------------------------------------------------------------- weather */}
        <section className="mb-20">
          <h2 className="text-3xl md:text-4xl font-medium tracking-tight mb-8 border-b border-gray-300 pb-4">
            What the weather has to do with it
          </h2>
          <p className="text-gray-700 text-lg leading-relaxed text-justify hyphens-auto mb-10">
            The weather does move the air quality around and which way each part of it pushes is pretty clear. Wind is the biggest
            help. On the windiest quarter of days only about 2 percent went above 100 while on the calmest quarter it
            was almost 10 percent and a really windy day was close to a guarantee of breathable air. Heat works the
            other way. The hottest quarter of days had about six times as many bad days as the coldest, mostly because
            of ozone. Rain helps a little by washing some of the soot out but a lot less than wind does. The clearest
            warning comes from these conditions together and not from any one of them. Days that were hot, calm and dry
            all at once went above 100 about 22 percent of the time against about 4 percent for every other day, so
            roughly five times as often. Put that mix in a city that already runs dirty in the middle of summer and that
            is basically the clearest warning sign in this data. But all the weather together still only explains
            somewhere between 17 and 27 percent of the ups and downs from one day to the next. Which means a lot of
            what makes the air bad is just not in the weather at all, things like smoke or traffic.
          </p>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <Figure
              file="images/eda/12_wind_vs_pm25.png"
              title="Windier days, cleaner air"
              caption="Each dot is one day in one city. The high soot days are almost all on the left where the wind stayed
              light. Once the top wind speed gets past about 30 km/h there are hardly any dirty days left."
              onZoom={open}
            />
            <Figure
              file="images/eda/08_ozone_vs_temp.png"
              title="Hotter days, more ozone"
              caption="Each dot is one day, coloured by its AQI. Ozone climbs with the temperature and the yellow and green
              dots, the worst days, are bunched up in the top right where it was hot and the ozone was high."
              onZoom={open}
            />
          </div>
        </section>

        {/* ---------------------------------------------------------------- predicting */}
        <section className="mb-20">
          <h2 className="text-3xl md:text-4xl font-medium tracking-tight mb-8 border-b border-gray-300 pb-4">
            Can a bad day be seen coming
          </h2>
          <p className="text-gray-700 text-lg leading-relaxed text-justify hyphens-auto">
            So the big question was whether a bad air day can be called ahead of time from only the weather, the season
            and where the city is. The answer is partly. Just guessing Moderate every single day is right 63 percent of
            the time since most days are Moderate. The best predictions this project could make from the weather were
            right about 72 percent of the time, which is a real improvement but not a huge one. Two very different ways
            of building those predictions were tuned separately and both ended up at almost exactly the same number.
            So it looks like that is about as much as the weather can tell and trying harder would not get much more
            out of it. The bad days are where
            it gets difficult. When the predictions were set up to be right as often as possible they only caught about
            one in four of the bad days and called most of the rest Moderate. When they were set up to care about the bad
            days as much as the ordinary ones they caught about seven out of ten. But that came with about three false
            alarms for every real warning, which is basically the main practical result of the whole project. A warning
            built from the weather can catch most bad days as long as people are fine with being told to be careful a
            bit more often than they need to be.
          </p>
        </section>

        {/* ---------------------------------------------------------------- health */}
        <section className="mb-20">
          <h2 className="text-3xl md:text-4xl font-medium tracking-tight mb-8 border-b border-gray-300 pb-4">
            The health side
          </h2>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start">
            <p className="text-gray-700 text-lg leading-relaxed text-justify hyphens-auto">
              The health side turned out to be the hardest to pin down. The expectation going in was that the cities
              with dirtier air would also report more asthma and COPD. That is not what showed up. Comparing each
              city's air with its asthma and COPD rates gave no clear link and the group of cities with the dirtiest
              air actually had the lowest rates of both. That does not mean dirty air is harmless since the medical
              research on that is very clear. It means one rate for a whole county gets mixed up with everything else
              about the people living there like smoking, age, income and how easy it is to see a doctor. The big coastal metros with the worst air also tend to have
              younger people and fewer smokers and those things pull the disease rates down harder than the air pushes
              them up. A disease like COPD also builds up over decades while this project only has one year of air. So
              this question needs much finer health numbers, by neighborhood and over many years, before it can be
              answered properly. But the bad days themselves are real and there are enough of them to matter for anyone
              who already has trouble breathing.
            </p>
            <Figure
              file="images/eda/09_pm25_vs_asthma.png"
              title="Soot against asthma, city by city"
              caption="Each dot is one city, its average soot level across the bottom and the share of adults with asthma up the
              side. The dots are scattered all over and the line through them even slopes slightly down, so one year of air
              and one county wide health rate cannot show the link on their own."
              onZoom={open}
            />
          </div>
        </section>

        {/* ---------------------------------------------------------------- what to do */}
        <section>
          <div className="bg-[#111111] text-gray-300 rounded-3xl px-8 md:px-14 py-14">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight text-white mb-8 max-w-4xl mx-auto">
              What to do with it
            </h2>
            <p className="text-lg leading-relaxed font-light max-w-4xl mx-auto text-justify hyphens-auto">
              In conclusion the overall pattern of bad air in these cities is pretty predictable but any one exact day
              is a lot harder to be called out. The pattern itself is pretty simple. Hot, calm, dry summer days in the cities that already run
              dirty are the days to watch, with cold still winter spells in the western basins as the second danger. For
              someone with asthma, COPD or a heart condition that means checking the actual air quality reading on those
              days and not just the temperature, keeping an inhaler close and moving hard exercise to the morning when
              ozone is lower. Parents and schools can do the same with outdoor time for kids, since kids breathe faster and
              spend more of the day outside. A warning built from the weather forecast can work as an early heads up and
              catch most of the bad days at the cost of some false alarms. But it is not a replacement for real pollution
              readings and smoke forecasts, since the very worst days are the ones driven by things the weather cannot
              see. For the cities themselves the same places come out worst again and again, so cutting traffic and
              industry exhaust in those places would help the most people. The
              next step to understand this better would be adding smoke and fire data, weather patterns that last several
              days and health records by neighborhood. Until then the simplest advice is basically to check the air before
              heading outside on any hot, still and sunny day.
            </p>
          </div>
        </section>
      </div>

      <Lightbox active={active} onClose={close} />
    </div>
  );
};

export default Conclusions;
